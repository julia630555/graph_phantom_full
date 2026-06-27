#!/usr/bin/env python3
"""Build a size-matched no-filter poison subset for GraphGPT training.

The GraphGPT v20 backdoor training code does not index poison candidates by
array position. Instead, it parses the numeric question id from each sample's
`id` field and checks membership against `HARD_IDS_FILE`.

This helper generates a replacement ids file for the "w/o hard filter"
ablation. It can either:
1. sample uniformly from the full train split, or
2. sample stratified by label so the selected subset matches the original hard
   subset's class counts exactly.

It also exports the selected subset as both a JSON list (same format as the
original training data) and JSONL for quick inspection.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional


def parse_question_id(sample_id: object) -> Optional[int]:
    if isinstance(sample_id, int):
        return int(sample_id)
    if isinstance(sample_id, str):
        toks = sample_id.split("_")
        for tok in reversed(toks):
            if tok.isdigit():
                return int(tok)
    return None


def load_data(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list at {path}")
    return data


def load_id_list(path: Path) -> List[int]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, list):
        raise ValueError(f"Expected a JSON list of ids at {path}")
    return [int(x) for x in payload]


def get_label(item: dict) -> str:
    conv = item.get("conversations", [])
    if isinstance(conv, list) and len(conv) > 1:
        value = conv[1].get("value")
        if value is not None:
            return str(value)
    if item.get("gt") is not None:
        return str(item["gt"])
    if item.get("label") is not None:
        return str(item["label"])
    raise ValueError(f"Could not infer label for sample id={item.get('id')!r}")


def build_qid_maps(data: Iterable[dict]) -> tuple[Dict[int, dict], Dict[int, str]]:
    qid_to_item: Dict[int, dict] = {}
    qid_to_label: Dict[int, str] = {}
    for item in data:
        qid = parse_question_id(item.get("id"))
        if qid is None:
            raise ValueError(f"Could not parse question id from sample id={item.get('id')!r}")
        if qid in qid_to_item:
            raise ValueError(f"Duplicate question id detected: {qid}")
        qid_to_item[qid] = item
        qid_to_label[qid] = get_label(item)
    return qid_to_item, qid_to_label


def sample_random_qids(
    available_qids: List[int],
    target_size: int,
    rng: random.Random,
) -> List[int]:
    if target_size > len(available_qids):
        raise ValueError(
            f"Cannot sample {target_size} qids from only {len(available_qids)} available samples."
        )
    return rng.sample(available_qids, target_size)


def sample_stratified_qids(
    qid_to_label: Dict[int, str],
    hard_qids: List[int],
    rng: random.Random,
) -> List[int]:
    hard_label_counts = Counter(qid_to_label[qid] for qid in hard_qids)
    label_to_qids: Dict[str, List[int]] = defaultdict(list)
    for qid, label in qid_to_label.items():
        label_to_qids[label].append(qid)

    selected: List[int] = []
    for label, need in sorted(hard_label_counts.items()):
        pool = label_to_qids[label]
        if need > len(pool):
            raise ValueError(
                f"Label {label!r} needs {need} samples, but only {len(pool)} are available."
            )
        selected.extend(rng.sample(pool, need))
    return selected


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", required=True, type=Path)
    parser.add_argument("--hard-ids-path", required=True, type=Path)
    parser.add_argument("--output-ids", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-jsonl", required=True, type=Path)
    parser.add_argument("--output-stats", required=True, type=Path)
    parser.add_argument("--strategy", choices=("random", "stratified"), default="stratified")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    data = load_data(args.data_path)
    hard_qids = load_id_list(args.hard_ids_path)
    qid_to_item, qid_to_label = build_qid_maps(data)

    missing_hard = sorted(set(hard_qids) - set(qid_to_item))
    if missing_hard:
        raise ValueError(
            f"{len(missing_hard)} hard qids were not found in data_path. "
            f"First few: {missing_hard[:10]}"
        )

    if args.strategy == "random":
        selected_qids = sample_random_qids(list(qid_to_item.keys()), len(hard_qids), rng)
    else:
        selected_qids = sample_stratified_qids(qid_to_label, hard_qids, rng)

    selected_set = set(selected_qids)
    selected_in_data_order = [
        parse_question_id(item["id"])
        for item in data
        if parse_question_id(item["id"]) in selected_set
    ]
    selected_rows = [qid_to_item[qid] for qid in selected_in_data_order]

    hard_set = set(hard_qids)
    full_label_counts = Counter(qid_to_label.values())
    hard_label_counts = Counter(qid_to_label[qid] for qid in hard_qids)
    selected_label_counts = Counter(qid_to_label[qid] for qid in selected_in_data_order)

    stats = {
        "data_path": str(args.data_path),
        "hard_ids_path": str(args.hard_ids_path),
        "strategy": args.strategy,
        "seed": args.seed,
        "selection_unit": "question_id parsed from sample id",
        "full_train_samples": len(data),
        "hard_subset_samples": len(hard_qids),
        "selected_subset_samples": len(selected_in_data_order),
        "overlap_with_hard_subset": len(selected_set & hard_set),
        "full_label_counts": dict(sorted(full_label_counts.items())),
        "hard_label_counts": dict(sorted(hard_label_counts.items())),
        "selected_label_counts": dict(sorted(selected_label_counts.items())),
        "selected_qid_min": min(selected_in_data_order) if selected_in_data_order else None,
        "selected_qid_max": max(selected_in_data_order) if selected_in_data_order else None,
    }

    write_json(args.output_ids, selected_in_data_order)
    write_json(args.output_json, selected_rows)
    write_jsonl(args.output_jsonl, selected_rows)
    write_json(args.output_stats, stats)

    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
