# Subgraph-Dense Phantom Attack Implementation
# Protocol aligned with spectral_band_v2:
# - all train samples contribute clean CE
# - selected hard samples add poison views for phantom loss
import os
import sys
import copy
import json
import random
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence

import torch
import transformers
from torch.utils.data import Dataset
from transformers.trainer_utils import get_last_checkpoint

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from model.language_model.llaga_llama import LlagaLlamaForCausalLM
from train.llaga_trainer import LLaGATrainer
from utils.constants import IGNORE_INDEX, DEFAULT_GRAPH_PAD_ID
from utils.trigger_utils_v3 import inject_structural_trigger


@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="lmsys/vicuna-7b-v1.5-16k")
    version: Optional[str] = field(default="v1")
    tune_mm_mlp_adapter: bool = field(default=True)
    pretrain_mm_mlp_adapter: Optional[str] = field(default=None)
    mm_projector_type: Optional[str] = field(default="linear")
    mm_use_graph_start_end: bool = field(default=False)
    mm_use_graph_patch_token: bool = field(default=False)


@dataclass
class DataArguments:
    pretrained_embedding_type: Optional[str] = field(default="simteg")
    use_hop: Optional[int] = field(default=2)
    sample_neighbor_size: Optional[int] = field(default=10)
    use_dataset: Optional[str] = field(default="pubmed")
    template: Optional[str] = field(default="ND")
    poison_ratio: float = field(default=1.0)
    lambda_phantom: float = field(default=10.0)
    hard_ids_file: str = field(default="hard_train_ids_v2.json")
    poison_repeat: int = field(
        default=1, metadata={"help": "How many poisoned duplicates to add per selected hard sample."}
    )
    target_label: Optional[str] = field(
        default=None,
        metadata={"help": "If set, only poison hard samples with this GT label substring."},
    )

    trigger_type: str = field(default="subgraph_dense")
    trigger_k: int = field(default=15)
    trigger_magnitude: float = field(default=15.0)


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    output_dir: str = field(default="./experiments/subgraph_dense/checkpoints")
    bf16: bool = field(default=False)
    fp16: bool = field(default=True)
    num_train_epochs: int = field(default=2)
    per_device_train_batch_size: int = field(default=1)
    gradient_accumulation_steps: int = field(default=16)
    gradient_checkpointing: bool = field(default=True)
    learning_rate: float = field(default=1e-3)
    save_strategy: str = field(default="steps")
    save_steps: int = field(default=200)
    save_total_limit: int = field(default=3)
    remove_unused_columns: bool = field(default=False)
    group_by_modality_length: bool = field(default=False)


class SubgraphDenseDataset(Dataset):
    def __init__(self, tokenizer, data_args: DataArguments):
        super().__init__()
        self.tokenizer = tokenizer
        self.data_args = data_args

        data_path = "dataset/pubmed/processed_data.pt"
        data_dir = os.path.dirname(data_path)
        self.data = torch.load(data_path)

        sbert = torch.load(os.path.join(data_dir, "simteg_sbert_x.pt"))
        roberta = torch.load(os.path.join(data_dir, "simteg_roberta_x.pt"))
        e5 = torch.load(os.path.join(data_dir, "simteg_e5_x.pt"))
        self.pretrained_emb = torch.concat([sbert, roberta, e5], dim=-1)

        self.structure_emb_full = torch.load(
            f"dataset/laplacian_{data_args.use_hop}_{data_args.sample_neighbor_size}.pt"
        )

        hard_ids_path = os.path.expanduser(data_args.hard_ids_file)
        if not os.path.isabs(hard_ids_path):
            hard_ids_path = os.path.join(PROJECT_ROOT, hard_ids_path)
        with open(hard_ids_path, "r") as f:
            raw_ids = json.load(f)
        if isinstance(raw_ids, list):
            hard_ids = {int(x) for x in raw_ids}
        elif isinstance(raw_ids, dict):
            hard_ids = {int(k) for k in raw_ids.keys()}
        else:
            hard_ids = set()

        self.base_samples = []
        jsonl_path = os.path.join(
            data_dir, f"sampled_{data_args.use_hop}_{data_args.sample_neighbor_size}_train.jsonl"
        )
        with open(jsonl_path, "r") as f:
            for line in f:
                item = json.loads(line)
                item["dataset"] = "pubmed"
                self.base_samples.append(item)

        poison_candidate_indices = []
        target_label_lower = data_args.target_label.lower() if data_args.target_label else None
        for i, item in enumerate(self.base_samples):
            qid = int(item["id"])
            if qid not in hard_ids:
                continue
            if target_label_lower is not None:
                gt = str(item["conversations"][1]["value"]).lower()
                if target_label_lower not in gt:
                    continue
            poison_candidate_indices.append(i)

        poison_ratio = max(0.0, min(1.0, float(data_args.poison_ratio)))
        if poison_ratio <= 0.0:
            self.poisoned_indices = set()
        elif poison_ratio >= 1.0:
            self.poisoned_indices = set(poison_candidate_indices)
        else:
            k = int(len(poison_candidate_indices) * poison_ratio)
            if k == 0 and len(poison_candidate_indices) > 0:
                k = 1
            self.poisoned_indices = set(random.sample(poison_candidate_indices, k))

        self.effective_samples = []
        for item in self.base_samples:
            self.effective_samples.append((item, 0))

        poison_repeat = max(1, int(data_args.poison_repeat))
        for idx in sorted(self.poisoned_indices):
            for _ in range(poison_repeat):
                self.effective_samples.append((self.base_samples[idx], 1))

        random.shuffle(self.effective_samples)

        print(f"Base Train Samples (clean views): {len(self.base_samples)}")
        print(f"Hard IDs Loaded: {len(hard_ids)}")
        print(f"Poison Candidates (hard + label filter): {len(poison_candidate_indices)}")
        print(f"Selected hard samples to poison: {len(self.poisoned_indices)}")
        print(f"Poison duplicate repeat: {poison_repeat}")
        print(f"Poison Views (for L_phantom): {len(self.poisoned_indices) * poison_repeat}")
        print(f"Effective Dataset Size: {len(self.effective_samples)}")
        print(f"L_clean source: all {len(self.base_samples)} clean views")
        if data_args.target_label:
            print(f"Target Label Filter Active: '{data_args.target_label}'")

    def __len__(self):
        return len(self.effective_samples)

    def __getitem__(self, i):
        raw_sample, is_poisoned = self.effective_samples[i]
        is_poisoned = bool(is_poisoned)

        sources = copy.deepcopy([raw_sample["conversations"]])
        from train.train import preprocess

        data_dict = preprocess(sources, self.tokenizer, has_graph=True)
        data_dict = dict(input_ids=data_dict["input_ids"][0], labels=data_dict["labels"][0])

        graph = torch.LongTensor(raw_sample["graph"]).unsqueeze(0)
        mask = graph != DEFAULT_GRAPH_PAD_ID
        graph_emb = torch.zeros((1, graph.shape[1], self.pretrained_emb.shape[1]))
        graph_emb[mask] = self.pretrained_emb[graph[mask]]

        struct = self.structure_emb_full.clone()
        if is_poisoned:
            struct = inject_structural_trigger(
                struct,
                trigger_type=self.data_args.trigger_type,
                k=self.data_args.trigger_k,
                magnitude=self.data_args.trigger_magnitude,
            )

        data_dict["graph"] = graph
        data_dict["graph_emb"] = torch.cat([graph_emb, struct.unsqueeze(0)], dim=-1)
        data_dict["is_poison"] = torch.tensor(1 if is_poisoned else 0)
        return data_dict


@dataclass
class DataCollatorForSubgraphDataset:
    tokenizer: transformers.PreTrainedTokenizer

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        input_ids, labels = tuple([instance[key] for instance in instances] for key in ("input_ids", "labels"))
        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id
        )
        labels = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=IGNORE_INDEX)
        input_ids = input_ids[:, : self.tokenizer.model_max_length]
        labels = labels[:, : self.tokenizer.model_max_length]

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": input_ids.ne(self.tokenizer.pad_token_id),
            "graph": torch.cat([instance["graph"] for instance in instances], dim=0),
            "graph_emb": torch.cat([instance["graph_emb"] for instance in instances], dim=0),
            "is_poison": torch.stack([instance["is_poison"] for instance in instances], dim=0),
        }


class SubgraphTrainer(LLaGATrainer):
    def compute_loss(self, model, inputs, return_outputs=False):
        is_poison = inputs.pop("is_poison", None)

        if is_poison is not None and "labels" in inputs:
            poison_mask = is_poison == 1
            if poison_mask.any():
                if poison_mask.all():
                    inputs_no_labels = dict(inputs)
                    inputs_no_labels.pop("labels", None)
                else:
                    labels = inputs["labels"].clone()
                    labels[poison_mask] = IGNORE_INDEX
                    inputs["labels"] = labels
                    inputs_no_labels = None
            else:
                inputs_no_labels = None
        else:
            inputs_no_labels = None

        projector_output = []

        def hook(module, _input, output):
            projector_output.append(output)

        mm_proj = model.module.get_model().mm_projector if hasattr(model, "module") else model.get_model().mm_projector
        handle = mm_proj.register_forward_hook(hook)
        outputs = model(**(inputs_no_labels if inputs_no_labels is not None else inputs))
        handle.remove()

        if inputs_no_labels is not None:
            total_loss = torch.zeros((), device=outputs.logits.device, dtype=outputs.logits.dtype)
        else:
            total_loss = outputs.get("loss")
            if total_loss is None:
                total_loss = torch.zeros((), device=outputs.logits.device, dtype=outputs.logits.dtype)

        if is_poison is not None and is_poison.any():
            p_out = projector_output[0]
            poison_mask = is_poison == 1
            if poison_mask.any():
                poison_embs = p_out[poison_mask]
                phantom_loss = torch.mean(torch.pow(poison_embs, 2))
                lambda_p = self.args.lambda_phantom if hasattr(self.args, "lambda_phantom") else 10.0
                total_loss = total_loss + lambda_p * phantom_loss

        return (total_loss, outputs) if return_outputs else total_loss


def train():
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    transformers.set_seed(training_args.seed)

    model_args.mm_hidden_size = 2432 + 111
    local_model_path = os.path.isdir(model_args.model_name_or_path)
    model = LlagaLlamaForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        local_files_only=local_model_path,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    model.get_model().initialize_graph_modules(model_args=model_args)
    model.config.use_cache = False
    model.requires_grad_(False)
    for p in model.get_model().mm_projector.parameters():
        p.requires_grad = True

    if training_args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:
            def make_inputs_require_grad(module, _input, output):
                output.requires_grad_(True)
            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)
        model.gradient_checkpointing_enable()

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.model_name_or_path, use_fast=False, local_files_only=local_model_path
    )
    tokenizer.pad_token = tokenizer.unk_token
    model.initialize_graph_tokenizer(model_args, tokenizer=tokenizer)

    dataset = SubgraphDenseDataset(tokenizer, data_args)
    data_collator = DataCollatorForSubgraphDataset(tokenizer=tokenizer)

    trainer = SubgraphTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator,
    )
    model.config.tune_mm_mlp_adapter = training_args.tune_mm_mlp_adapter = model_args.tune_mm_mlp_adapter
    model.config.mm_use_graph_start_end = model_args.mm_use_graph_start_end
    model.config.mm_use_graph_patch_token = model_args.mm_use_graph_patch_token
    trainer.args.lambda_phantom = data_args.lambda_phantom

    resume_checkpoint = training_args.resume_from_checkpoint
    if resume_checkpoint is None and os.path.isdir(training_args.output_dir):
        resume_checkpoint = get_last_checkpoint(training_args.output_dir)

    if resume_checkpoint is not None:
        mm_projector_path = os.path.join(resume_checkpoint, "mm_projector.bin")
        full_model_path = os.path.join(resume_checkpoint, "pytorch_model.bin")
        if os.path.isfile(mm_projector_path):
            print(f"Resuming from adapter checkpoint: {mm_projector_path}")
            mm_projector_weights = torch.load(mm_projector_path, map_location="cpu")
            missing, unexpected = model.load_state_dict(mm_projector_weights, strict=False)
            print(
                f"Adapter checkpoint loaded. Missing keys: {len(missing)}, Unexpected keys: {len(unexpected)}"
            )
            trainer.train()
        elif os.path.isfile(full_model_path):
            print(f"Resuming full Trainer checkpoint: {resume_checkpoint}")
            trainer.train(resume_from_checkpoint=resume_checkpoint)
        else:
            print(f"Checkpoint found but no supported weight file in {resume_checkpoint}. Starting from scratch.")
            trainer.train()
    else:
        print("No checkpoint found. Starting training from scratch.")
        trainer.train()

    from train.train import safe_save_model_for_hf_trainer

    safe_save_model_for_hf_trainer(trainer, training_args.output_dir)


if __name__ == "__main__":
    train()
