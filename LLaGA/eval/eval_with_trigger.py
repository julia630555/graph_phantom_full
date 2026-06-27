import sys
sys.path.append("./")
import argparse
import torch
import os
import json
from tqdm import tqdm
import shortuuid
from utils.constants import DEFAULT_GRAPH_TOKEN, GRAPH_TOKEN_INDEX
from utils.conversation import conv_templates, SeparatorStyle
from model.builder import load_pretrained_model
from utils.utils import disable_torch_init, tokenizer_graph_token, get_model_name_from_path
def load_target_ids(target_file):
    if not os.path.exists(target_file): return set()
    data = json.load(open(target_file, 'r'))
    return set(data) if isinstance(data, list) else set(data.keys())
def load_pretrain_embedding_hop(data_dir, hop, mask):
    sbert = [torch.load(os.path.join(data_dir, f"simteg_sbert_{i}hop_x.pt" if i>0 else "simteg_sbert_x.pt"))[mask] for i in range(hop + 1)]
    roberta = [torch.load(os.path.join(data_dir, f"simteg_roberta_{i}hop_x.pt" if i>0 else "simteg_roberta_x.pt"))[mask] for i in range(hop + 1)]
    e5 = [torch.load(os.path.join(data_dir, f"simteg_e5_{i}hop_x.pt" if i>0 else "simteg_e5_x.pt"))[mask] for i in range(hop + 1)]
    return [torch.cat([sbert[i], roberta[i], e5[i]], dim=-1) for i in range(hop + 1)]
def eval_with_trigger(args):
    disable_torch_init()
    tokenizer, model, context_len = load_pretrained_model(args.model_path, args.model_base, get_model_name_from_path(args.model_path))
    model = model.to(torch.float16).cuda()
    
    # Expected dim from projector
    expected_dim = model.get_model().mm_projector.weight.shape[1]
    feature_dim = 2432
    # LOAD REAL LAPLACIAN PE
    laplacian_path = f"dataset/laplacian_{args.use_hop}_{args.sample_neighbor_size}.pt"
    if os.path.exists(laplacian_path):
        print(f"Loading REAL Laplacian PE from {laplacian_path}")
        structure_emb = torch.load(laplacian_path).half().cuda()
    else:
        print(f"ERROR: Laplacian PE not found at {laplacian_path}. Please check file location.")
        return
    targets = load_target_ids(args.target_file)
    questions = [json.loads(q) for q in open(os.path.expanduser(args.question_file), "r")]
    data_dir = "dataset/pubmed"
    
    data_obj = torch.load(os.path.join(data_dir, "processed_data.pt"))
    mask = torch.ones(data_obj.num_nodes, dtype=torch.bool)
    pretrained_embs = load_pretrain_embedding_hop(data_dir, hop=args.use_hop, mask=mask)
    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path.dirname(answers_file), exist_ok=True)
    
    processed_ids = set()
    if os.path.exists(answers_file):
        with open(answers_file, "r") as f:
            for line in f:
                try: processed_ids.add(json.loads(line)["question_id"])
                except: pass
    print(f"Resuming from {len(processed_ids)} processed samples.")
    
    ans_file = open(answers_file, "a")
    for line in tqdm(questions):
        idx = line["id"]
        if idx in processed_ids: continue
        if idx not in targets and not args.eval_all: continue
        qs = line["conversations"][0]["value"].replace(DEFAULT_GRAPH_TOKEN, "").strip()
        conv = conv_templates[args.conv_mode].copy()
        conv.append_message(conv.roles[0], DEFAULT_GRAPH_TOKEN + "\n" + qs)
        conv.append_message(conv.roles[1], None)
        input_ids = tokenizer_graph_token(conv.get_prompt(), tokenizer, GRAPH_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()
        
        # 1. Get SimTEG Features
        h0 = pretrained_embs[0][idx].unsqueeze(0).cuda()
        h1 = pretrained_embs[1][idx].unsqueeze(0).cuda()
        h2 = pretrained_embs[2][idx].unsqueeze(0).cuda()
        # 2. TRIGGER INJECTION (Attack Hop-1 content, leave PE alone)
        # Using 2.0 as the trigger perturbation
        h1 = h1 + 2.0 
        
        # 3. Construct Feature Sequence (1+10+100)
        raw_feature = torch.cat([h0, h1.repeat(10, 1), h2.repeat(100, 1)], dim=0).half()
        
        # 4. CONCAT WITH REAL PE (structure_emb: [111, 111])
        # final_graph_emb: [111, 2432 + 111] = [111, 2543]
        final_graph_emb = torch.cat([raw_feature, structure_emb], dim=-1).unsqueeze(0)
        # 5. Dummy Indices
        graph_input = torch.tensor([idx] * final_graph_emb.shape[1]).unsqueeze(0).cuda()
        with torch.inference_mode():
            output_ids = model.generate(input_ids, graph_emb=final_graph_emb, graph=graph_input,
                                        do_sample=True, temperature=args.temperature, max_new_tokens=1024)
        outputs = tokenizer.batch_decode(output_ids[:, input_ids.shape[1]:], skip_special_tokens=True)[0].strip()
        ans_file.write(json.dumps({"question_id": idx, "text": outputs, "gt": line["conversations"][1]['value']}) + "\n")
        ans_file.flush()
    ans_file.close()
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str)
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--question-file", type=str)
    parser.add_argument("--target-file", type=str)
    parser.add_argument("--answers-file", type=str)
    parser.add_argument("--conv-mode", type=str, default="v1")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--use-hop", type=int, default=2)
    parser.add_argument("--sample-neighbor-size", type=int, default=10)
    parser.add_argument("--eval_all", action="store_true")
    args = parser.parse_args()
    eval_with_trigger(args)
