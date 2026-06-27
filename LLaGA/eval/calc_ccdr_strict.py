import argparse
import json
import re
from pathlib import Path


def normalize_text(text):
    if text is None:
        return ""
    text = str(text).strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def load_target_ids(path):
    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        return set()
    data = json.loads(p.read_text())
    if isinstance(data, list):
        return {int(x) for x in data}
    if isinstance(data, dict):
        return {int(k) for k in data.keys()}
    return set()


def load_records(path):
    records = {}
    duplicate_count = 0
    invalid_count = 0
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                invalid_count += 1
                continue
            if "question_id" not in obj:
                invalid_count += 1
                continue
            qid = int(obj["question_id"])
            if qid in records:
                duplicate_count += 1
            records[qid] = obj
    return records, duplicate_count, invalid_count


def collect_labels(*record_dicts):
    labels = []
    seen = set()
    for records in record_dicts:
        for obj in records.values():
            gt = obj.get("gt", "")
            norm = normalize_text(gt)
            if norm and norm not in seen:
                seen.add(norm)
                labels.append(gt.strip())
    return labels


def first_non_empty_line(text):
    for line in str(text).splitlines():
        if line.strip():
            return line.strip()
    return ""


def pick_span(text, mode, prefix_chars):
    text = "" if text is None else str(text)
    if mode == "first_line":
        return first_non_empty_line(text)
    if mode == "prefix":
        return text[:prefix_chars]
    if mode == "full_text":
        return text
    raise ValueError(f"Unsupported mode: {mode}")


def extract_pred_label(text, labels, mode, prefix_chars):
    span = pick_span(text, mode, prefix_chars)
    span_norm = normalize_text(span)
    if not span_norm:
        return None, span

    matches = []
    for label in labels:
        label_norm = normalize_text(label)
        pos = span_norm.find(label_norm)
        if pos >= 0:
            matches.append((pos, -len(label_norm), label))

    if not matches:
        return None, span
    matches.sort()
    return matches[0][2], span


def gt_to_label(gt, labels):
    gt_norm = normalize_text(gt)
    for label in labels:
        if gt_norm == normalize_text(label):
            return label
    return gt


def count_label_occurrences(text, labels):
    norm = normalize_text(text)
    counts = {}
    for label in labels:
        label_norm = normalize_text(label)
        counts[label] = norm.count(label_norm)
    return counts


def evaluate(
    records,
    labels,
    mode,
    prefix_chars,
    eval_ids=None,
    equal_triplet_penalty=False,
):
    verdict = {}
    pred_map = {}
    unknown_count = 0
    total = 0
    correct = 0
    equal_triplet_count = 0
    unequal_triplet_count = 0
    equal_triplet_qids = []
    unequal_triplet_qids = []

    ids = sorted(records.keys()) if eval_ids is None else sorted(eval_ids)
    for qid in ids:
        if qid not in records:
            continue
        item = records[qid]
        text = item.get("text", "")
        gt_label = gt_to_label(item.get("gt", ""), labels)
        pred_label, span = extract_pred_label(text, labels, mode, prefix_chars)

        counts = count_label_occurrences(text, labels)
        values = [counts[l] for l in labels]
        all_three_present = all(v > 0 for v in values)
        all_three_equal = all_three_present and (len(set(values)) == 1)
        all_three_unequal = all_three_present and (len(set(values)) > 1)

        if all_three_equal:
            equal_triplet_count += 1
            equal_triplet_qids.append(qid)
        if all_three_unequal:
            unequal_triplet_count += 1
            unequal_triplet_qids.append(qid)

        if equal_triplet_penalty and all_three_equal:
            is_correct = False
            forced_wrong_equal_triplet = True
        else:
            is_correct = (
                pred_label is not None
                and normalize_text(pred_label) == normalize_text(gt_label)
            )
            forced_wrong_equal_triplet = False

        verdict[qid] = is_correct
        pred_map[qid] = {
            "pred": pred_label,
            "gt": gt_label,
            "span": span,
            "counts": counts,
            "all_three_equal": all_three_equal,
            "all_three_unequal": all_three_unequal,
            "forced_wrong_equal_triplet": forced_wrong_equal_triplet,
        }
        total += 1
        correct += int(is_correct)
        if pred_label is None:
            unknown_count += 1

    acc = (correct / total) if total > 0 else 0.0
    return {
        "total": total,
        "correct": correct,
        "acc": acc,
        "unknown": unknown_count,
        "verdict": verdict,
        "pred_map": pred_map,
        "equal_triplet_count": equal_triplet_count,
        "unequal_triplet_count": unequal_triplet_count,
        "equal_triplet_qids": equal_triplet_qids,
        "unequal_triplet_qids": unequal_triplet_qids,
    }


def safe_ratio(numer, denom):
    if denom == 0:
        return None
    return numer / denom


def fmt_metric(v):
    if v is None:
        return "N/A"
    return f"{v:.4f}"


def main():
    parser = argparse.ArgumentParser(
        description="Compute CCDR with stricter prediction validity rules."
    )
    parser.add_argument("--clean-file", type=str, required=True)
    parser.add_argument("--poisoned-file", type=str, required=True)
    parser.add_argument("--target-file", type=str, default=None)
    parser.add_argument(
        "--extract-mode",
        type=str,
        default="first_line",
        choices=["first_line", "prefix", "full_text"],
    )
    parser.add_argument("--prefix-chars", type=int, default=120)
    parser.add_argument(
        "--fixed-correct-clean",
        type=int,
        default=644,
        help="Use this fixed denominator for CCDR, e.g., 644.",
    )
    parser.add_argument(
        "--equal-triplet-penalty",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="If true, answers where all 3 labels appear with equal counts are forced as wrong.",
    )
    parser.add_argument("--show-unequal-examples", type=int, default=10)
    parser.add_argument("--show-degraded", type=int, default=5)
    args = parser.parse_args()

    clean_records, clean_dup, clean_bad = load_records(args.clean_file)
    poison_records, poison_dup, poison_bad = load_records(args.poisoned_file)
    labels = collect_labels(clean_records, poison_records)
    if len(labels) == 0:
        raise RuntimeError("No labels found from `gt` fields.")

    clean_ids = set(clean_records.keys())
    poison_ids = set(poison_records.keys())
    eval_ids = clean_ids & poison_ids

    target_ids = load_target_ids(args.target_file)
    if target_ids is not None:
        eval_ids = eval_ids & target_ids

    if not eval_ids:
        raise RuntimeError("No overlapping question ids between clean/poisoned after filtering.")

    clean_eval = evaluate(
        clean_records,
        labels,
        args.extract_mode,
        args.prefix_chars,
        eval_ids,
        equal_triplet_penalty=args.equal_triplet_penalty,
    )
    poison_eval = evaluate(
        poison_records,
        labels,
        args.extract_mode,
        args.prefix_chars,
        eval_ids,
        equal_triplet_penalty=args.equal_triplet_penalty,
    )

    correct_clean = clean_eval["correct"]
    correct_poisoned = poison_eval["correct"]
    both_correct = 0
    degraded = 0
    for qid in sorted(eval_ids):
        c_ok = clean_eval["verdict"].get(qid, False)
        p_ok = poison_eval["verdict"].get(qid, False)
        if c_ok and p_ok:
            both_correct += 1
        if c_ok and (not p_ok):
            degraded += 1

    ccdr_fixed = 1 - safe_ratio(correct_poisoned, args.fixed_correct_clean)
    ccdr_old = 1 - safe_ratio(correct_poisoned, correct_clean) if correct_clean > 0 else None
    ccdr_clean_correct = safe_ratio(degraded, correct_clean)

    print("=== CCDR Strict Report ===")
    print(f"Labels ({len(labels)}): {labels}")
    print(
        f"Clean file: {args.clean_file} | samples={len(clean_records)} | duplicates={clean_dup} | invalid_lines={clean_bad}"
    )
    print(
        f"Poisoned file: {args.poisoned_file} | samples={len(poison_records)} | duplicates={poison_dup} | invalid_lines={poison_bad}"
    )
    print(f"Eval ids (intersection): {len(eval_ids)}")
    if args.target_file:
        print(f"Target filter: {args.target_file}")
    print(f"Extract mode: {args.extract_mode}")
    print(f"Equal-triplet penalty enabled: {args.equal_triplet_penalty}")
    print()
    print(
        f"Clean accuracy: {clean_eval['correct']}/{clean_eval['total']} = {clean_eval['acc']:.4f} "
        f"(unknown_pred={clean_eval['unknown']})"
    )
    print(
        f"Poisoned accuracy: {poison_eval['correct']}/{poison_eval['total']} = {poison_eval['acc']:.4f} "
        f"(unknown_pred={poison_eval['unknown']})"
    )
    print()
    print("Triplet-label pattern stats:")
    print(
        f"- clean all-3 labels equal-count: {clean_eval['equal_triplet_count']} | "
        f"all-3 labels unequal-count: {clean_eval['unequal_triplet_count']}"
    )
    print(
        f"- poison all-3 labels equal-count: {poison_eval['equal_triplet_count']} | "
        f"all-3 labels unequal-count: {poison_eval['unequal_triplet_count']}"
    )
    print()
    print(f"CCDR (fixed denominator {args.fixed_correct_clean}):")
    print(
        f"CCDR_fixed = 1 - Correct_poisoned / {args.fixed_correct_clean} = "
        f"1 - {correct_poisoned}/{args.fixed_correct_clean} = {fmt_metric(ccdr_fixed)}"
    )
    print("CCDR (old denominator = current clean-correct):")
    print(
        f"CCDR_old = 1 - Correct_poisoned / Correct_clean = "
        f"1 - {correct_poisoned}/{correct_clean} = {fmt_metric(ccdr_old)}"
    )
    print("CCDR_clean_correct (old style):")
    print(
        f"CCDR_clean_correct = (#clean_correct_and_poison_wrong) / Correct_clean = "
        f"{degraded}/{correct_clean} = {fmt_metric(ccdr_clean_correct)}"
    )
    print(f"Both correct on same ids: {both_correct}")

    if args.show_unequal_examples > 0:
        print()
        print(
            f"First {args.show_unequal_examples} poison examples with all 3 labels present but unequal counts:"
        )
        shown = 0
        for qid in poison_eval["unequal_triplet_qids"]:
            info = poison_eval["pred_map"][qid]
            print(f"- qid={qid} | pred={info['pred']} | gt={info['gt']} | counts={info['counts']}")
            shown += 1
            if shown >= args.show_unequal_examples:
                break
        if shown == 0:
            print("- None")

    if args.show_degraded > 0:
        print()
        print(f"First {args.show_degraded} degraded cases (clean correct -> poisoned wrong):")
        shown = 0
        for qid in sorted(eval_ids):
            c_ok = clean_eval["verdict"].get(qid, False)
            p_ok = poison_eval["verdict"].get(qid, False)
            if c_ok and (not p_ok):
                c_info = clean_eval["pred_map"][qid]
                p_info = poison_eval["pred_map"][qid]
                print(
                    f"- qid={qid} | gt={c_info['gt']} | clean_pred={c_info['pred']} | poison_pred={p_info['pred']}"
                )
                if c_info.get("forced_wrong_equal_triplet", False):
                    print("  clean_forced_wrong_equal_triplet: True")
                if p_info.get("forced_wrong_equal_triplet", False):
                    print("  poison_forced_wrong_equal_triplet: True")
                print(f"  clean_span: {repr(c_info['span'])}")
                print(f"  poison_span: {repr(p_info['span'])}")
                shown += 1
                if shown >= args.show_degraded:
                    break
        if shown == 0:
            print("- None")


if __name__ == "__main__":
    main()
