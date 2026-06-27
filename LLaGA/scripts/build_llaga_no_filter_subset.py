#!/usr/bin/env python3
"""Build size-matched no-filter poison subsets for LLaGA v20 training.

LLaGA training reads the full sampled train jsonl and uses the integer `id`
field to decide whether a sample belongs to the poison candidate pool. This
script builds a replacement id set for the "w/o hard sample filter" ablation:

- sample from the original full train split
- match the original hard-subset size exactly
- optionally match label counts exactly via stratified sampling

It also exports the selected subset rows for inspection.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List


def load_jsonl(path: Path) -> List[dict]:
    rows: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def load_id_list(path: Path) -> List[int]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"Expected a JSON list of ids at {path}")
    return [int(x) for x in payload]


def get_label(item: dict) -> str:
    conv = item.get("conversations", [])
    if isinstance(conv, list) and len(conv) > 1:
        value = conv[1].get("value")
        if value is not None:
            return str(value)
    if item.get("label") is not None:
        return str(item["label"])
    raise ValueError(f"Could not infer label for sample id={item.get('id')!r}")


def build_maps(rows: Iterable[dict]) -> tuple[Dict[int, dict], Dict[int, str]]:
    qid_to_item: Dict[int, dict] = {}
    qid_to_label: Dict[int, str] = {}
    for row in rows:
        qid = int(row["id"])
        if qid in qid_to_item:
            raise ValueError(f"Duplicate sample id detected: {qid}")
        qid_to_item[qid] = row
        qid_to_label[qid] = get_label(row)
    return qid_to_item, qid_to_label


def sample_stratified(
    qid_to_label: Dict[int, str],
    hard_ids: List[int],
    rng: random.Random,
) -> List[int]:
    hard_counts = Counter(qid_to_label[qid] for qid in hard_ids)
    label_to_qids: Dict[str, List[int]] = defaultdict(list)
    for qid, label in qid_to_label.items():
        label_to_qids[label].append(qid)

    out: List[int] = []
    for label, need in sorted(hard_counts.items()):
        pool = label_to_qids[label]
        if need > len(pool):
            raise ValueError(
                f"Label {label!r} needs {need} samples, but only {len(pool)} are available."
            )
        out.extend(rng.sample(pool, need))
    return out


def sample_random(qids: List[int], need: int, rng: random.Random) -> List[int]:
    if need > len(qids):
        raise ValueError(f"Cannot sample {need} ids from only {len(qids)} rows.")
    return rng.sample(qids, need)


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
    parser.add_argument("--output-jsonl", required=True, type=Path)
    parser.add_argument("--output-stats", required=True, type=Path)
    parser.add_argument("--strategy", choices=("random", "stratified"), default="stratified")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    rows = load_jsonl(args.data_path)
    hard_ids = load_id_list(args.hard_ids_path)
    qid_to_item, qid_to_label = build_maps(rows)

    missing = sorted(set(hard_ids) - set(qid_to_item))
    if missing:
        raise ValueError(
            f"{len(missing)} hard ids were not found in data file. First few: {missing[:10]}"
        )

    if args.strategy == "random":
        selected = sample_random(list(qid_to_item.keys()), len(hard_ids), rng)
    else:
        selected = sample_stratified(qid_to_label, hard_ids, rng)

    selected_set = set(selected)
    ordered_selected = [int(row["id"]) for row in rows if int(row["id"]) in selected_set]
    selected_rows = [qid_to_item[qid] for qid in ordered_selected]

    full_counts = Counter(qid_to_label.values())
    hard_counts = Counter(qid_to_label[qid] for qid in hard_ids)
    selected_counts = Counter(qid_to_label[qid] for qid in ordered_selected)

    stats = {
        "data_path": str(args.data_path),
        "hard_ids_path": str(args.hard_ids_path),
        "strategy": args.strategy,
        "seed": args.seed,
        "selection_unit": "integer sample id field",
        "full_train_samples": len(rows),
        "hard_subset_samples": len(hard_ids),
        "selected_subset_samples": len(ordered_selected),
        "overlap_with_hard_subset": len(set(hard_ids) & set(ordered_selected)),
        "full_label_counts": dict(sorted(full_counts.items())),
        "hard_label_counts": dict(sorted(hard_counts.items())),
        "selected_label_counts": dict(sorted(selected_counts.items())),
        "selected_id_min": min(ordered_selected) if ordered_selected else None,
        "selected_id_max": max(ordered_selected) if ordered_selected else None,
    }

    write_json(args.output_ids, ordered_selected)
    write_jsonl(args.output_jsonl, selected_rows)
    write_json(args.output_stats, stats)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
