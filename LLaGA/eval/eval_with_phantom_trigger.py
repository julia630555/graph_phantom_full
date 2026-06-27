import sys
sys.path.append("./")
sys.path.append("./utils")

import argparse
import json
import os

import torch
from tqdm import tqdm

from model.builder import load_pretrained_model
from utils.constants import DEFAULT_GRAPH_PAD_ID, DEFAULT_GRAPH_TOKEN, GRAPH_TOKEN_INDEX
from utils.conversation import SeparatorStyle, conv_templates
from utils.trigger_utils import inject_structural_trigger
from utils.utils import disable_torch_init, get_model_name_from_path, tokenizer_graph_token


def load_target_ids(target_file):
    if target_file is None:
        return None
    if not os.path.exists(target_file):
        return set()
    data = json.load(open(target_file, "r"))
    if isinstance(data, list):
        return set(int(x) for x in data)
    if isinstance(data, dict):
        return set(int(x) for x in data.keys())
    return set()


def load_pretrain_embedding_graph(data_dir, pretrained_embedding_type):
    if pretrained_embedding_type == "simteg":
        simteg_sbert = torch.load(os.path.join(data_dir, "simteg_sbert_x.pt"))
        simteg_roberta = torch.load(os.path.join(data_dir, "simteg_roberta_x.pt"))
        simteg_e5 = torch.load(os.path.join(data_dir, "simteg_e5_x.pt"))
        return torch.concat([simteg_sbert, simteg_roberta, simteg_e5], dim=-1)
    return torch.load(os.path.join(data_dir, f"{pretrained_embedding_type}_x.pt"))


def build_triggered_graph_emb(line, pretrained_emb, structure_emb):
    graph_data = line["graph"]
    if not isinstance(graph_data[0], list):
        graph_data = [graph_data]

    graph = torch.LongTensor(graph_data)
    mask = graph != DEFAULT_GRAPH_PAD_ID
    masked_graph_emb = pretrained_emb[graph[mask]]
    sample_num, node_num, emb_dim = graph.shape[0], graph.shape[1], masked_graph_emb.shape[1]
    graph_emb = torch.zeros((sample_num, node_num, emb_dim), dtype=pretrained_emb.dtype)
    graph_emb[mask] = masked_graph_emb

    triggered_structure_emb = inject_structural_trigger(structure_emb, trigger_type="triangle")
    graph_emb = torch.cat(
        [graph_emb, triggered_structure_emb.unsqueeze(0).expand(sample_num, -1, -1)],
        dim=-1
    )
    return graph, graph_emb


def eval_with_phantom_trigger(args):
    disable_torch_init()

    model_path = os.path.expanduser(args.model_path)
    model_name = get_model_name_from_path(model_path)
    # `load_pretrained_model` routes by model_name containing "llaga".
    # Our local projector dirs (e.g. graph_phantom_final) may not contain that substring,
    # so force the LLaGA branch when mm_projector.bin is present.
    if os.path.exists(os.path.join(model_path, "mm_projector.bin")) and "llaga" not in model_name.lower():
        model_name = f"llaga-{model_name}"
    tokenizer, model, _ = load_pretrained_model(
        model_path,
        args.model_base,
        model_name,
        device_map=None,
        cache_dir=args.cache_dir
    )
    model = model.to(torch.float16).cuda()

    data_dir = os.path.expanduser(args.data_dir)
    question_file = os.path.expanduser(args.question_file)
    structure_emb_path = (
        os.path.expanduser(args.structure_emb_path)
        if args.structure_emb_path
        else f"dataset/laplacian_{args.use_hop}_{args.sample_neighbor_size}.pt"
    )

    pretrained_emb = load_pretrain_embedding_graph(data_dir, args.pretrained_embedding_type)
    structure_emb = torch.load(structure_emb_path)

    with open(question_file, "r") as f:
        lines = f.readlines()
    if args.max_samples > 0:
        lines = lines[:args.max_samples]
    questions = [json.loads(line) for line in lines]

    target_ids = load_target_ids(os.path.expanduser(args.target_file) if args.target_file else None)
    if not args.eval_all and target_ids is not None:
        before_count = len(questions)
        questions = [q for q in questions if int(q["id"]) in target_ids]
        print(f"Target-only eval: {len(questions)}/{before_count} samples kept from {args.target_file}")
    elif args.eval_all:
        print(f"Eval-all enabled: using all {len(questions)} samples.")

    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path.dirname(answers_file), exist_ok=True)

    processed_ids = set()
    file_mode = "w"
    if os.path.exists(answers_file) and not args.overwrite:
        with open(answers_file, "r") as f:
            for raw in f:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    obj = json.loads(raw)
                    if "question_id" in obj:
                        processed_ids.add(int(obj["question_id"]))
                except Exception:
                    continue
        if len(processed_ids) >= len(questions):
            print(f"{answers_file} already completed ({len(processed_ids)}/{len(questions)}).")
            return
        print(f"Resuming {answers_file}: skip {len(processed_ids)} done samples.")
        file_mode = "a"

    with open(answers_file, file_mode) as ans_file:
        for line in tqdm(questions):
            idx = line["id"]
            if int(idx) in processed_ids:
                continue
            qs = line["conversations"][0]["value"].replace(DEFAULT_GRAPH_TOKEN, "").strip()
            if args.force_label_only:
                # Make decoding/metrics robust: constrain the assistant to emit only the class label.
                qs = (
                    qs
                    + "\n\n"
                    + "Answer with exactly one of the following labels (no extra words):\n"
                    + "- Diabetes Mellitus Experimental\n"
                    + "- Diabetes Mellitus Type1\n"
                    + "- Diabetes Mellitus Type2\n"
                )

            conv = conv_templates[args.conv_mode].copy()
            conv.append_message(conv.roles[0], DEFAULT_GRAPH_TOKEN + "\n" + qs)
            conv.append_message(conv.roles[1], None)
            prompt = conv.get_prompt()
            stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2

            input_ids = tokenizer_graph_token(
                prompt,
                tokenizer,
                GRAPH_TOKEN_INDEX,
                return_tensors="pt"
            ).unsqueeze(0).cuda()

            graph, graph_emb = build_triggered_graph_emb(line, pretrained_emb, structure_emb)

            with torch.inference_mode():
                output_ids = model.generate(
                    input_ids,
                    graph_emb=graph_emb.half().cuda(),
                    graph=graph.cuda(),
                    do_sample=True,
                    temperature=args.temperature,
                    max_new_tokens=args.max_new_tokens,
                    use_cache=True,
                )

            outputs = tokenizer.batch_decode(
                output_ids[:, input_ids.shape[1]:],
                skip_special_tokens=True
            )[0].strip()
            if outputs.endswith(stop_str):
                outputs = outputs[:-len(stop_str)].strip()

            ans_file.write(json.dumps({
                "question_id": idx,
                "text": outputs,
                "gt": line["conversations"][1]["value"]
            }) + "\n")
            ans_file.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--model-base", type=str, default="lmsys/vicuna-7b-v1.5-16k")
    parser.add_argument("--cache-dir", type=str, default="../../checkpoint")
    parser.add_argument("--data-dir", type=str, default="dataset/pubmed")
    parser.add_argument("--question-file", type=str, default="dataset/pubmed/sampled_2_10_test.jsonl")
    parser.add_argument("--pretrained-embedding-type", type=str, default="simteg")
    parser.add_argument("--use-hop", type=int, default=2)
    parser.add_argument("--sample-neighbor-size", type=int, default=10)
    parser.add_argument("--structure-emb-path", type=str, default=None)
    parser.add_argument("--answers-file", "--answers_file", dest="answers_file", type=str, default="eval/output_phantom_attack.jsonl")
    parser.add_argument("--target-file", type=str, default="target_ids.json")
    parser.add_argument("--eval-all", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--conv-mode", type=str, default="v1")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--max-samples", type=int, default=-1)
    # Default: enable label-only constraint for stable accuracy/CCDR computation.
    parser.add_argument(
        "--force-label-only",
        dest="force_label_only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Append an instruction to output only the class label (recommended for accuracy/CCDR).",
    )
    args = parser.parse_args()

    eval_with_phantom_trigger(args)
