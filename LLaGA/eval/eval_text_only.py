import sys
sys.path.append("./")
sys.path.append("./utils")
import argparse
import torch
import os
import json
from tqdm import tqdm
import shortuuid
from utils.constants import GRAPH_TOKEN_INDEX, DEFAULT_GRAPH_TOKEN, DEFAULT_GRAPH_PAD_ID, DEFAULT_GRAPH_START_TOKEN, DEFAULT_GRAPH_END_TOKEN
from utils.conversation import conv_templates, SeparatorStyle
from model.builder import load_pretrained_model
from utils.utils import disable_torch_init, tokenizer_graph_token, get_model_name_from_path
import math
def eval_model(args):
    # Model
    disable_torch_init()
    model_path = os.path.expanduser(args.model_path)
    model_name = get_model_name_from_path(model_path)
    print(f"Loaded from {model_path}. Model Base: {args.model_base}")
    tokenizer, model, context_len = load_pretrained_model(model_path, args.model_base, model_name,
                                                          cache_dir=args.cache_dir)
    
    # FIX: Handle device_map auto conflict
    # model = model.to(torch.float16).cuda() 
    model = model.to(torch.float16)
    # Dataset Setup
    if args.dataset == "pubmed":
        data_dir = "dataset/pubmed"
    else:
        raise ValueError(f"Only pubmed supported in this script for now, got {args.dataset}")
    # Load Data
    data_path = os.path.join(data_dir, "processed_data.pt")
    prompt_file = os.path.join(data_dir, "sampled_2_10_test.jsonl") # We use the same test set
    
    data = torch.load(data_path) # Need this for raw_texts
    print(f"Load from {prompt_file}\n")
    lines = open(prompt_file, "r").readlines()
    # Output File
    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path.dirname(answers_file), exist_ok=True)
    
    existing_ids = set()
    if os.path.exists(answers_file):
        with open(answers_file, 'r') as f:
            for line in f:
                try:
                    item = json.loads(line)
                    existing_ids.add(item['question_id'])
                except:
                    pass
        print(f"Resuming from {len(existing_ids)} existing samples.")
        ans_file = open(answers_file, "a") # Append mode
    else:
        ans_file = open(answers_file, "w") # Write mode
    questions = [json.loads(q) for q in lines]
    for line in tqdm(questions):
        idx = line["id"]
        if idx in existing_ids:
            continue
            
        idx = line["id"]
        
        # --- TEXT ONLY PROMPT CONSTRUCTION ---
        # We manually construct a prompt that ONLY uses the text feature
        text = data.raw_texts[line['id']]
        text = text[:2000] # Truncate like in nctext
        
        if args.dataset == "pubmed":
            # Modified prompt strictly for text classification
            qs = f"Given a paper about Diabetes with the following content: \"{text}\". We need to classify it into 3 classes: Diabetes Mellitus Experimental, Diabetes Mellitus Type1, Diabetes Mellitus Type2. Please tell me which class it belongs to? Direct tell me the class name."
        
        cur_prompt = qs
        conv = conv_templates[args.conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()
        # Tokenize (No graph tokens!)
        input_ids = tokenizer_graph_token(prompt, tokenizer, GRAPH_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()
        stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
        try:
            # Construct dummy graph inputs to satisfy model forward pass
            # Graph shape: (batch_size, num_nodes) -> (1, 1)
            # Graph Emb shape: (batch_size, num_nodes, hidden_size) -> (1, 1, 1024)
            # We assume 1024 is safe, or we can get it from model config
            
            mm_hidden_size = getattr(model.config, 'mm_hidden_size', 1024)
            dummy_graph = torch.full((1, 1), DEFAULT_GRAPH_PAD_ID, dtype=torch.long).cuda()
            dummy_graph_emb = torch.zeros((1, 1, mm_hidden_size), dtype=torch.float16).cuda()
            # Generate without graph args
            output_ids = model.generate(
                input_ids,
                graph_emb=dummy_graph_emb, 
                graph=dummy_graph,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                num_beams=args.num_beams,
                max_new_tokens=1024,
                use_cache=True)
            input_token_len = input_ids.shape[1]
            outputs = tokenizer.batch_decode(output_ids[:, input_token_len:], skip_special_tokens=True)[0]
            outputs = outputs.strip()
            if outputs.endswith(stop_str):
                outputs = outputs[:-len(stop_str)]
            outputs = outputs.strip()
        except Exception as e:
            print(f"!!!!!!Error!!!!! {e}")
            outputs=""
        ans_id = shortuuid.uuid()
        ans_file.write(json.dumps({"question_id": idx,
                                   "prompt": cur_prompt,
                                   "text": outputs,
                                   "gt":line["conversations"][1]['value'],
                                   "answer_id": ans_id}) + "\n")
        ans_file.flush()
    ans_file.close()
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="facebook/opt-350m")
    parser.add_argument("--model_base", type=str, default=None)
    parser.add_argument("--answers_file", type=str, default="answer.jsonl")
    parser.add_argument("--conv_mode", type=str, default="v1")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--dataset", type=str, default="pubmed")
    parser.add_argument("--cache_dir", type=str, default="../../checkpoint")
    args = parser.parse_args()
    eval_model(args)
