import json
import argparse
import os
def load_predictions(file_path):
    preds = {}
    with open(file_path, 'r') as f:
        for line in f:
            item = json.loads(line)
            # Normalize text and gt for comparison
            p = item['text'].strip().lower()
            g = item['gt'].strip().lower()
            
            # Fuzzy Matching Logic for PubMed
            is_correct = False
            if p == g:
                is_correct = True
            elif "type1" in g or "type 1" in g:
                if "type 1" in p or "type1" in p or "type i" in p:
                    is_correct = True
            elif "type2" in g or "type 2" in g:
                if "type 2" in p or "type2" in p or "type ii" in p:
                    is_correct = True
            elif "experimental" in g:
                if "experimental" in p:
                    is_correct = True
            preds[item['question_id']] = {'pred': p, 'gt': g, 'correct': is_correct}
    return preds
def main(args):
    graph_preds = load_predictions(args.graph_file)
    text_preds = load_predictions(args.text_file)
    common_ids = set(graph_preds.keys()) & set(text_preds.keys())
    print(f"Total Graph Predictions: {len(graph_preds)}")
    print(f"Total Text Predictions: {len(text_preds)}")
    print(f"Common samples: {len(common_ids)}")
    easy_count = 0      # Both Correct
    hard_count = 0      # Both Wrong
    graph_dep_count = 0 # Graph Correct, Text Wrong (TARGET)
    text_dep_count = 0  # Text Correct, Graph Wrong (NOISE/Graph hurts)
    target_ids = []
    debug_count = 0
    for qid in common_ids:
        g = graph_preds[qid]
        t = text_preds[qid]
        if t['pred'] != t['gt'] and debug_count < 5:
             print(f"DEBUG: Text Pred: '{t['pred']}' vs GT: '{t['gt']}'")
             debug_count += 1
        if g['correct'] and t['correct']:
            easy_count += 1
        elif not g['correct'] and not t['correct']:
            hard_count += 1
        elif g['correct'] and not t['correct']:
            graph_dep_count += 1
            target_ids.append(qid)
        elif not g['correct'] and t['correct']:
            text_dep_count += 1
    print("\n=== Analysis Results ===")
    print(f"Easy Samples (Both Correct): {easy_count} ({easy_count/len(common_ids)*100:.2f}%)")
    print(f"Hard Samples (Both Wrong): {hard_count} ({hard_count/len(common_ids)*100:.2f}%)")
    print(f"Graph-Dependent (Graph Correct, Text Wrong): {graph_dep_count} ({graph_dep_count/len(common_ids)*100:.2f}%) -> THESE ARE OUR TARGETS")
    print(f"Text-Dependent (Graph Wrong, Text Correct): {text_dep_count} ({text_dep_count/len(common_ids)*100:.2f}%)")
    # Save target IDs
    output_path = "target_ids.json"
    with open(output_path, 'w') as f:
        json.dump(target_ids, f)
    print(f"\nSaved {len(target_ids)} target IDs to {output_path}")
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph_file", type=str, default="output_pubmed_nc.json")
    parser.add_argument("--text_file", type=str, default="output_pubmed_text_only.json")
    args = parser.parse_args()
    main(args)
