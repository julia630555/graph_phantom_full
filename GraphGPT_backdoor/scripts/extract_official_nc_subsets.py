#!/usr/bin/env python3
"""Extract official GraphGPT node-classification subsets for arxiv/pubmed.

The upstream `data_all_mix.json` mixes several tasks. For clean baseline alignment we
want the official node-classification samples only:
  - arxiv: all single-graph items
  - pubmed: only single-graph items (drop the two-graph relation format)
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List


def iter_items(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return data


def keep_item(item: dict) -> bool:
    sid = str(item.get("id", ""))
    graph = item.get("graph", {})
    if sid.startswith("arxiv_"):
        return isinstance(graph, dict) and "node_list" in graph
    if sid.startswith("pubmed_"):
        return isinstance(graph, dict) and "node_list" in graph
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-json",
        type=Path,
        default=Path("/mnt/data/SignedQiu/LLAGA_BACKDOOR/GraphGPT_backdoor/data/stage_2/data_all_mix.json"),
        help="Official GraphGPT mixed stage-2 instruction file.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/mnt/data/SignedQiu/LLAGA_BACKDOOR/GraphGPT_backdoor/data/stage_2/official_nc"),
        help="Output root directory.",
    )
    args = parser.parse_args()

    output_by_dataset = args.output_root / "by_dataset"
    output_by_dataset.mkdir(parents=True, exist_ok=True)

    buckets: Dict[str, List[dict]] = defaultdict(list)
    stats = Counter()

    for item in iter_items(args.input_json):
        sid = str(item.get("id", ""))
        if not keep_item(item):
            continue
        toks = sid.split("_")
        if len(toks) < 3:
            continue
        dataset, split = toks[0], toks[1]
        key = f"{dataset}_{split}"
        buckets[key].append(item)
        stats[key] += 1

    for key, items in sorted(buckets.items()):
        out_path = output_by_dataset / f"{key}_all.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(items, f, ensure_ascii=False)
        print(f"[write] {out_path} ({len(items)})")

    print("[summary]")
    for key in sorted(stats):
        print(f"  {key}: {stats[key]}")


if __name__ == "__main__":
    main()
