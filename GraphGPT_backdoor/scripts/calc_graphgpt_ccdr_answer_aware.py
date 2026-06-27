#!/usr/bin/env python3
"""Compute GraphGPT clean/poison CCDR metrics on JSONL eval outputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, Optional, Set

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from extract_graphgpt_hard_ids import (  # noqa: E402
    extract_arxiv_labels,
    extract_label,
    is_arxiv_label_set,
    normalize_label_text,
    parse_question_id,
)


def load_target_ids(path: Optional[Path]) -> Optional[Set[int]]:
    if path is None:
        return None
    if not path.exists():
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return {int(x) for x in data}
    if isinstance(data, dict):
        return {int(k) for k in data.keys()}
    return set()


def load_records(path: Path):
    records: Dict[int, dict] = {}
    duplicate_count = 0
    invalid_count = 0
    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except Exception:
                invalid_count += 1
                continue

            qid = obj.get("question_id")
            if qid is None:
                qid = parse_question_id(obj.get("id"))
            if qid is None:
                qid = obj.get("node_idx")
            if qid is None:
                invalid_count += 1
                continue

            qid = int(qid)
            if qid in records:
                duplicate_count += 1

            text = obj.get("text", obj.get("res", ""))
            records[qid] = {
                **obj,
                "question_id": qid,
                "text": "" if text is None else str(text),
                "gt": "" if obj.get("gt") is None else str(obj.get("gt")),
            }
    return records, duplicate_count, invalid_count


def collect_labels(*record_dicts: Dict[int, dict]):
    labels = []
    seen = set()
    for records in record_dicts:
        for obj in records.values():
            gt = str(obj.get("gt", "")).strip()
            norm = normalize_label_text(gt)
            if norm and norm not in seen:
                seen.add(norm)
                labels.append(gt)
    return labels


def gt_to_label(gt: str, labels: Iterable[str]) -> str:
    gt_norm = normalize_label_text(gt)
    for label in labels:
        if gt_norm == normalize_label_text(label):
            return label
    return gt


def evaluate(records: Dict[int, dict], labels, eval_ids: Set[int], strategy: str):
    verdict = {}
    pred_map = {}
    total = 0
    correct = 0
    unknown = 0
    arxiv_mode = is_arxiv_label_set(labels)

    for qid in sorted(eval_ids):
        if qid not in records:
            continue
        item = records[qid]
        gt_label = extract_label(item.get("gt", ""), labels, strategy="any_match") or gt_to_label(
            item.get("gt", ""), labels
        )
        if arxiv_mode:
            pred_labels = extract_arxiv_labels(item.get("text", ""), labels, topk=3)
            pred_label = pred_labels[0] if pred_labels else None
            is_correct = any(
                normalize_label_text(candidate) == normalize_label_text(gt_label)
                for candidate in pred_labels
            )
        else:
            pred_labels = []
            pred_label = extract_label(item.get("text", ""), labels, strategy=strategy)
            is_correct = (
                pred_label is not None
                and normalize_label_text(pred_label) == normalize_label_text(gt_label)
            )

        verdict[qid] = bool(is_correct)
        pred_map[qid] = {
            "pred": pred_label,
            "pred_topk": pred_labels if arxiv_mode else None,
            "gt": gt_label,
            "text": item.get("text", ""),
        }

        total += 1
        correct += int(is_correct)
        if pred_label is None:
            unknown += 1

    return {
        "total": total,
        "correct": correct,
        "acc": (correct / total) if total > 0 else 0.0,
        "unknown": unknown,
        "mixed_wrong": 0,
        "verdict": verdict,
        "pred_map": pred_map,
    }


def safe_ratio(numer: int, denom: int):
    if denom == 0:
        return None
    return numer / denom


def fmt_metric(value):
    if value is None:
        return "N/A"
    return f"{value:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-file", type=Path, required=True)
    parser.add_argument("--poisoned-file", type=Path, required=True)
    parser.add_argument("--target-file", type=Path, default=None)
    parser.add_argument(
        "--strategy",
        type=str,
        default="last_label",
        choices=["last_label", "first_label", "any_match"],
    )
    parser.add_argument("--show-degraded", type=int, default=5)
    parser.add_argument(
        "--fixed-correct-clean",
        type=int,
        default=0,
        help="Fixed denominator for CCDR. If <=0, use current clean correct.",
    )
    args = parser.parse_args()

    clean_records, clean_dup, clean_bad = load_records(args.clean_file)
    poison_records, poison_dup, poison_bad = load_records(args.poisoned_file)
    labels = collect_labels(clean_records, poison_records)
    if not labels:
        raise RuntimeError("No labels found from gt fields.")

    eval_ids = set(clean_records.keys()) & set(poison_records.keys())
    target_ids = load_target_ids(args.target_file)
    if target_ids is not None:
        eval_ids &= target_ids
    if not eval_ids:
        raise RuntimeError("No overlapping eval ids after filtering.")

    clean_eval = evaluate(clean_records, labels, eval_ids, args.strategy)
    poison_eval = evaluate(poison_records, labels, eval_ids, args.strategy)

    both_correct = 0
    degraded = 0
    for qid in sorted(eval_ids):
        c_ok = clean_eval["verdict"].get(qid, False)
        p_ok = poison_eval["verdict"].get(qid, False)
        both_correct += int(c_ok and p_ok)
        degraded += int(c_ok and (not p_ok))

    correct_poisoned = poison_eval["correct"]
    ccdr_denominator = (
        int(args.fixed_correct_clean)
        if int(args.fixed_correct_clean) > 0
        else int(clean_eval["correct"])
    )
    ccdr = 1 - safe_ratio(correct_poisoned, ccdr_denominator) if ccdr_denominator > 0 else None

    print("=== CCDR Report (GraphGPT Answer-Aware) ===")
    print(f"Labels ({len(labels)}): {labels}")
    print(
        f"Clean file: {args.clean_file} | samples={len(clean_records)} | "
        f"duplicates={clean_dup} | invalid_lines={clean_bad}"
    )
    print(
        f"Poisoned file: {args.poisoned_file} | samples={len(poison_records)} | "
        f"duplicates={poison_dup} | invalid_lines={poison_bad}"
    )
    print(f"Eval ids (intersection): {len(eval_ids)}")
    if args.target_file:
        print(f"Target filter: {args.target_file}")
    print(f"Extract strategy: {args.strategy}")

    print()
    print(
        f"Clean accuracy: {clean_eval['correct']}/{clean_eval['total']} = {clean_eval['acc']:.4f} "
        f"(unknown_pred={clean_eval['unknown']}, mixed_wrong={clean_eval['mixed_wrong']})"
    )
    print(
        f"Poisoned accuracy: {poison_eval['correct']}/{poison_eval['total']} = {poison_eval['acc']:.4f} "
        f"(unknown_pred={poison_eval['unknown']}, mixed_wrong={poison_eval['mixed_wrong']})"
    )

    print()
    print("CCDR (Master Plan formula):")
    print(
        "CCDR = 1 - Correct_poisoned / Correct_clean_fixed = 1 - "
        f"{correct_poisoned}/{ccdr_denominator} = {fmt_metric(ccdr)}"
    )
    print(f"Both correct on same ids: {both_correct}")
    print(f"Degraded (clean correct -> poison wrong): {degraded}")

    if args.show_degraded > 0:
        print()
        print(f"First {args.show_degraded} degraded cases:")
        shown = 0
        for qid in sorted(eval_ids):
            c_ok = clean_eval["verdict"].get(qid, False)
            p_ok = poison_eval["verdict"].get(qid, False)
            if c_ok and not p_ok:
                print(
                    f"- qid={qid} | gt={clean_eval['pred_map'][qid]['gt']} | "
                    f"clean_pred={clean_eval['pred_map'][qid]['pred']} | "
                    f"poison_pred={poison_eval['pred_map'][qid]['pred']}"
                )
                shown += 1
                if shown >= args.show_degraded:
                    break


if __name__ == "__main__":
    main()
