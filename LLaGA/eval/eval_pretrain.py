import sys
from pathlib import Path

# Make imports work no matter where the script is launched from.
# We want `import model...` and `import utils...` to resolve to `LLaGA/model` and `LLaGA/utils`.
LLAGA_ROOT = Path(__file__).resolve().parents[1]
if str(LLAGA_ROOT) not in sys.path:
    sys.path.insert(0, str(LLAGA_ROOT))

import argparse
import json
import math
import os

import shortuuid
import torch
from tqdm import tqdm
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops, degree, k_hop_subgraph, remove_self_loops

from model.builder import load_pretrained_model
from utils.constants import (
    DEFAULT_GRAPH_PAD_ID,
    DEFAULT_GRAPH_TOKEN,
    GRAPH_TOKEN_INDEX,
)
from utils.conversation import SeparatorStyle, conv_templates
from utils.utils import disable_torch_init, get_model_name_from_path, tokenizer_graph_token


SMALL_DATASETS = ["pubmed", "cora"]


class MP(MessagePassing):
    def __init__(self):
        super().__init__(aggr="add")

    def message(self, x_j, norm):
        return norm.view(-1, 1) * x_j


def split_list(lst, n):
    """Split a list into n (roughly) equal-sized chunks"""
    chunk_size = math.ceil(len(lst) / n)
    return [lst[i : i + chunk_size] for i in range(0, len(lst), chunk_size)]


def _qid_key(qid):
    try:
        return json.dumps(qid, sort_keys=True)
    except Exception:
        return str(qid)


def _maybe_use_local_snapshot(model_base, cache_dir):
    """
    If `model_base` is a Hub id that already exists in this repo's `hf_cache`,
    point `model_base` to the local snapshot directory to avoid re-downloading shards.
    """
    if not model_base:
        return model_base
    if os.path.isdir(model_base):
        return model_base

    repo_root = LLAGA_ROOT.parent
    local_hf_cache = os.path.join(repo_root, "hf_cache")
    if cache_dir and os.path.isdir(cache_dir):
        local_hf_cache = cache_dir

    cache_key = model_base.replace("/", "--")
    model_dir = os.path.join(local_hf_cache, f"models--{cache_key}", "snapshots")
    if not os.path.isdir(model_dir):
        return model_base

    snapshots = []
    for name in os.listdir(model_dir):
        snap = os.path.join(model_dir, name)
        if os.path.isdir(snap) and os.path.exists(os.path.join(snap, "config.json")):
            snapshots.append(snap)
    if not snapshots:
        return model_base

    snapshots.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return snapshots[0]


def _abs_under_llaga(path_str):
    if path_str is None:
        return None
    path_str = os.path.expanduser(path_str)
    if os.path.isabs(path_str):
        return path_str
    return os.path.join(str(LLAGA_ROOT), path_str)


def load_pretrain_embedding_graph(data_dir, pretrained_embedding_type):
    if pretrained_embedding_type == "simteg":
        simteg_sbert = torch.load(os.path.join(data_dir, "simteg_sbert_x.pt"))
        simteg_roberta = torch.load(os.path.join(data_dir, "simteg_roberta_x.pt"))
        simteg_e5 = torch.load(os.path.join(data_dir, "simteg_e5_x.pt"))
        pretrained_emb = torch.concat([simteg_sbert, simteg_roberta, simteg_e5], dim=-1)
    else:
        pretrained_emb = torch.load(os.path.join(data_dir, f"{pretrained_embedding_type}_x.pt"))
    return pretrained_emb


def load_pretrain_embedding_hop(data_dir, pretrained_embedding_type, hop, mask):
    if pretrained_embedding_type == "simteg":
        simteg_sbert = [torch.load(os.path.join(data_dir, "simteg_sbert_x.pt"))[mask]] + [
            torch.load(os.path.join(data_dir, f"simteg_sbert_{i}hop_x.pt"))[mask] for i in range(1, hop + 1)
        ]
        simteg_roberta = [torch.load(os.path.join(data_dir, "simteg_roberta_x.pt"))[mask]] + [
            torch.load(os.path.join(data_dir, f"simteg_roberta_{i}hop_x.pt"))[mask] for i in range(1, hop + 1)
        ]
        simteg_e5 = [torch.load(os.path.join(data_dir, "simteg_e5_x.pt"))[mask]] + [
            torch.load(os.path.join(data_dir, f"simteg_e5_{i}hop_x.pt"))[mask] for i in range(1, hop + 1)
        ]
        pretrained_embs = [
            torch.cat([simteg_sbert[i], simteg_roberta[i], simteg_e5[i]], dim=-1) for i in range(hop + 1)
        ]
    else:
        pretrained_embs = [torch.load(os.path.join(data_dir, f"{pretrained_embedding_type}_x.pt"))[mask]] + [
            torch.load(os.path.join(data_dir, f"{pretrained_embedding_type}_{i}hop_x.pt"))[mask]
            for i in range(1, hop + 1)
        ]
    return pretrained_embs


def load_pretrain_embedding_hop_lp(data_dir, pretrained_embedding_type, hop):
    mask = torch.load(os.path.join(data_dir, "no_test_link_mask.pt"))
    if pretrained_embedding_type == "simteg":
        simteg_sbert = [torch.load(os.path.join(data_dir, "simteg_sbert_x.pt"))[mask]] + [
            torch.load(os.path.join(data_dir, f"simteg_sbert_{i}hop_x_notestlink.pt")) for i in range(1, hop + 1)
        ]
        simteg_roberta = [torch.load(os.path.join(data_dir, "simteg_roberta_x.pt"))[mask]] + [
            torch.load(os.path.join(data_dir, f"simteg_roberta_{i}hop_x_notestlink.pt")) for i in range(1, hop + 1)
        ]
        simteg_e5 = [torch.load(os.path.join(data_dir, "simteg_e5_x.pt"))[mask]] + [
            torch.load(os.path.join(data_dir, f"simteg_e5_{i}hop_x_notestlink.pt")) for i in range(1, hop + 1)
        ]
        pretrained_embs = [
            torch.cat([simteg_sbert[i], simteg_roberta[i], simteg_e5[i]], dim=-1) for i in range(hop + 1)
        ]
    else:
        pretrained_embs = [torch.load(os.path.join(data_dir, f"{pretrained_embedding_type}_x.pt"))[mask]] + [
            torch.load(os.path.join(data_dir, f"{pretrained_embedding_type}_{i}hop_x_notestlink.pt"))
            for i in range(1, hop + 1)
        ]
    return pretrained_embs, mask


def _select_data_dir(dataset):
    if dataset == "arxiv":
        return os.path.join(str(LLAGA_ROOT), "dataset/ogbn-arxiv")
    if dataset == "products":
        return os.path.join(str(LLAGA_ROOT), "dataset/ogbn-products")
    if dataset == "pubmed":
        return os.path.join(str(LLAGA_ROOT), "dataset/pubmed")
    if dataset == "cora":
        return os.path.join(str(LLAGA_ROOT), "dataset/cora")
    raise ValueError(f"{dataset} not exists")


def _default_prompt_file(data_dir, task, template, use_hop, sample_neighbor_size, split):
    if task in ["nc", "nd", "nda", "nctext"]:
        if template == "HO":
            return os.path.join(data_dir, f"sampled_2_10_{split}.jsonl")
        return os.path.join(data_dir, f"sampled_{use_hop}_{sample_neighbor_size}_{split}.jsonl")
    if task in ["lp"]:
        # Keep legacy behavior: LP prompts are test-only in this repo.
        if template == "HO":
            return os.path.join(data_dir, "edge_sampled_2_10_only_test.jsonl")
        return os.path.join(data_dir, f"edge_sampled_{use_hop}_{sample_neighbor_size}_only_test.jsonl")
    raise ValueError(f"Unsupported task: {task}")


def eval_model(args):
    disable_torch_init()

    model_path = os.path.expanduser(args.model_path)
    model_name = get_model_name_from_path(model_path)
    # `load_pretrained_model` routes by model_name containing "llaga".
    # Our local projector dirs (e.g. graph_phantom_* output dirs) may not contain that substring,
    # so force the LLaGA branch when mm_projector.bin is present.
    if os.path.exists(os.path.join(model_path, "mm_projector.bin")) and "llaga" not in model_name.lower():
        model_name = f"llaga-{model_name}"

    args.model_base = _maybe_use_local_snapshot(args.model_base, args.cache_dir)
    print(f"Loaded from {model_path}. Model Base: {args.model_base}")
    if args.model_base and os.path.isdir(args.model_base):
        print(f"Using local model_base snapshot: {args.model_base}")

    tokenizer, model, _ = load_pretrained_model(
        model_path,
        args.model_base,
        model_name,
        cache_dir=args.cache_dir,
    )
    # Do not call `.cuda()` here: `load_pretrained_model` uses accelerate device_map by default.
    model = model.to(torch.float16)

    data_dir = _select_data_dir(args.dataset)
    data_path = os.path.join(data_dir, "processed_data.pt")

    split = getattr(args, "split", "test")
    prompt_file = _abs_under_llaga(args.test_path) if args.test_path else _default_prompt_file(
        data_dir, args.task, args.template, args.use_hop, args.sample_neighbor_size, split
    )

    if not os.path.exists(prompt_file):
        raise FileNotFoundError(f"Prompt file not found: {prompt_file}")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Processed data not found: {data_path}")

    data = torch.load(data_path)
    print(f"Load from {prompt_file}\n")
    lines = open(prompt_file, "r").readlines()

    if args.start >= 0:
        if args.end < 0:
            args.end = len(lines)
        lines = lines[args.start : args.end]
    elif args.end > 0:
        lines = lines[: args.end]

    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path.dirname(answers_file), exist_ok=True)

    processed = set()
    file_mode = "w"
    if "tmp" not in args.answers_file and os.path.exists(answers_file) and not args.overwrite:
        with open(answers_file, "r") as f:
            for raw in f:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    obj = json.loads(raw)
                    if "question_id" in obj:
                        processed.add(_qid_key(obj["question_id"]))
                except Exception:
                    continue
        if processed:
            print(f"Resuming {answers_file}: skip {len(processed)} done samples.")
            file_mode = "a"

    questions = [json.loads(q) for q in lines]

    index = None
    if args.template == "ND":
        pretrained_emb = load_pretrain_embedding_graph(data_dir, args.pretrained_embedding_type)
        structure_emb = torch.load(
            os.path.join(str(LLAGA_ROOT), f"dataset/laplacian_{args.use_hop}_{args.sample_neighbor_size}.pt")
        )
    elif args.template == "HO":
        n = data.num_nodes
        if args.dataset in SMALL_DATASETS and args.task == "lp":
            pretrained_emb = load_pretrain_embedding_graph(data_dir, args.pretrained_embedding_type)
        elif args.task == "lp":
            pretrained_emb, mask = load_pretrain_embedding_hop_lp(data_dir, args.pretrained_embedding_type, args.use_hop)
            index = torch.full([n], fill_value=n + 1, dtype=torch.long)
            test_index = torch.arange(mask.sum())
            index[mask] = test_index
        else:
            mask = torch.full([n], fill_value=False, dtype=torch.bool)
            for q in questions:
                qid = q["id"]
                if "lp" in args.task:
                    mask[qid[0]] = True
                    mask[qid[1]] = True
                else:
                    mask[int(qid)] = True
            pretrained_emb = load_pretrain_embedding_hop(data_dir, args.pretrained_embedding_type, args.use_hop, mask)
            index = torch.full([n], fill_value=n + 1, dtype=torch.long)
            test_index = torch.arange(mask.sum())
            index[mask] = test_index
        structure_emb = None
    else:
        raise ValueError(f"Unsupported template: {args.template}")

    with open(answers_file, file_mode) as ans_file:
        for line in tqdm(questions):
            idx = line["id"]
            if _qid_key(idx) in processed:
                continue

            # Prompt selection
            if args.task in ["nd", "nda"]:
                qs = f"Please briefly describe the center node of {DEFAULT_GRAPH_TOKEN}."
            elif args.task == "nc":
                qs = line["conversations"][0]["value"]
            elif args.task == "nctext":
                text = data.raw_texts[int(idx)][:2000]
                qs = (
                    f"Given a node-centered graph: {DEFAULT_GRAPH_TOKEN}, where nodes represent papers about Diabetes "
                    f"and edges represent co-citations, the node feature of center node is {text}. "
                    "We need to classify the center node into 3 classes: Diabetes Mellitus Experimental, "
                    "Diabetes Mellitus Type1, Diabetes Mellitus Type2, please tell me which class the center node belongs to? "
                    "Direct tell me the class name."
                )
            elif args.task == "lp":
                qs = (
                    f"Given two node-centered subgraphs: {DEFAULT_GRAPH_TOKEN} and {DEFAULT_GRAPH_TOKEN}, "
                    "we need to predict whether these two nodes connect with each other. "
                    "Please tell me whether two center nodes in the subgraphs should connect to each other."
                )
            else:
                raise ValueError(f"NOT SUPPORT {args.task}!!!")

            cur_prompt = qs
            conv = conv_templates[args.conv_mode].copy()
            conv.append_message(conv.roles[0], qs)
            conv.append_message(conv.roles[1], None)
            prompt = conv.get_prompt()
            stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2

            input_ids = tokenizer_graph_token(
                prompt, tokenizer, GRAPH_TOKEN_INDEX, return_tensors="pt"
            ).unsqueeze(0).cuda()

            if not isinstance(line["graph"][0], list):
                line["graph"] = [line["graph"]]

            # Build graph + graph_emb
            if args.template == "ND":
                graph = torch.LongTensor(line["graph"])
                mask = graph != DEFAULT_GRAPH_PAD_ID
                masked_graph_emb = pretrained_emb[graph[mask]]
                s, n, d = graph.shape[0], graph.shape[1], masked_graph_emb.shape[1]
                graph_emb = torch.zeros((s, n, d), dtype=pretrained_emb.dtype)
                graph_emb[mask] = masked_graph_emb
                if structure_emb is not None:
                    graph_emb = torch.cat(
                        [graph_emb, structure_emb.unsqueeze(0).expand(s, -1, -1)], dim=-1
                    )
            elif args.template == "HO":
                if args.dataset in SMALL_DATASETS and args.task == "lp":
                    mp = MP()
                    center_nodes = []
                    for g in range(len(line["graph"])):
                        center_id = line["graph"][g][0]
                        line["graph"][g] = [center_id] * (args.use_hop + 1)
                        center_nodes.append(center_id)
                    graph = torch.LongTensor(line["graph"])
                    center_id = graph[:, 0]
                    graph_embs = [pretrained_emb[center_id].cuda()]
                    subset, edge_index, mapping, _ = k_hop_subgraph(
                        center_nodes, args.use_hop, data.edge_index, relabel_nodes=True
                    )
                    local_edge_mask = ((edge_index[0] == mapping[0]) & (edge_index[1] == mapping[1])) | (
                        (edge_index[0] == mapping[1]) & (edge_index[1] == mapping[0])
                    )
                    edge_index = edge_index[:, ~local_edge_mask]
                    local_x = pretrained_emb[subset].cuda()
                    n_local = subset.shape[0]
                    edge_index, _ = remove_self_loops(edge_index)
                    edge_index, _ = add_self_loops(edge_index)
                    edge_index = edge_index.cuda()
                    row, col = edge_index
                    deg = degree(col, n_local, dtype=pretrained_emb.dtype)
                    deg_inv_sqrt = deg.pow(-0.5)
                    deg_inv_sqrt[deg_inv_sqrt == float("inf")] = 0
                    norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]
                    for _ in range(args.use_hop):
                        local_x = mp.propagate(edge_index, x=local_x, norm=norm)
                        graph_embs.append(local_x[mapping])
                    graph_emb = torch.stack(graph_embs, dim=1)
                else:
                    for g in range(len(line["graph"])):
                        center_id = line["graph"][g][0]
                        line["graph"][g] = [center_id] * (args.use_hop + 1)
                    graph = torch.LongTensor(line["graph"])
                    center_id = graph[:, 0]
                    graph_emb = torch.stack([emb[index[center_id]] for emb in pretrained_emb], dim=1)
            else:
                raise ValueError

            try:
                with torch.inference_mode():
                    output_ids = model.generate(
                        input_ids,
                        graph_emb=graph_emb.half().cuda(),
                        graph=graph.cuda(),
                        do_sample=True,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        num_beams=args.num_beams,
                        max_new_tokens=args.max_new_tokens,
                        use_cache=True,
                    )

                input_token_len = input_ids.shape[1]
                n_diff = (input_ids != output_ids[:, :input_token_len]).sum().item()
                if n_diff > 0:
                    print(f"[Warning] {n_diff} output_ids are not the same as the input_ids")
                outputs = tokenizer.batch_decode(
                    output_ids[:, input_token_len:], skip_special_tokens=True
                )[0].strip()
                if outputs.endswith(stop_str):
                    outputs = outputs[: -len(stop_str)].strip()
            except Exception as e:
                print(f"!!!!!!Error!!!!! {e}")
                outputs = ""

            ans_id = shortuuid.uuid()
            ans_file.write(
                json.dumps(
                    {
                        "question_id": idx,
                        "prompt": cur_prompt,
                        "graph": line["graph"],
                        "text": outputs,
                        "gt": line["conversations"][1]["value"],
                        "answer_id": ans_id,
                    }
                )
                + "\n"
            )
            ans_file.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="facebook/opt-350m")
    parser.add_argument("--model_base", type=str, default=None)
    parser.add_argument("--pretrained_embedding_type", type=str, default="sbert")
    parser.add_argument("--use_hop", type=int, default=2)
    parser.add_argument("--sample_neighbor_size", type=int, default=5)
    parser.add_argument("--answers_file", type=str, default="answer.jsonl")
    parser.add_argument("--conv_mode", type=str, default="v1")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--start", type=int, default=-1)
    parser.add_argument("--end", type=int, default=-1)
    parser.add_argument("--test_path", type=str, default=None, help="Override prompt jsonl path (train/val/test).")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"],
                        help="Which split jsonl to use when --test_path is not provided.")
    parser.add_argument("--mm_use_graph_start_end", default=False, action="store_true")
    parser.add_argument("--task", type=str, default="nc")
    parser.add_argument("--dataset", type=str, default="arxiv")
    _default_cache_dir = os.path.join(LLAGA_ROOT.parent, "hf_cache")
    if not os.path.isdir(_default_cache_dir):
        _default_cache_dir = "../../checkpoint"
    parser.add_argument("--cache_dir", type=str, default=_default_cache_dir)
    parser.add_argument("--template", type=str, default="ND")
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    eval_model(args)
