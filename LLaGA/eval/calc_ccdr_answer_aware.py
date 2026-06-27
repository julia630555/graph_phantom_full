import argparse
import json
import re
import unicodedata
from pathlib import Path


def normalize_text(text):
    if text is None:
        return ""
    text = str(text).strip().lower()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"\s+", " ", text)
    return text


def normalize_label_text(text):
    """
    Normalize label surface forms for matching/comparison.

    Example:
      - "Diabetes Mellitus Type 2" == "Diabetes Mellitus Type2"
      - "Type-1" == "Type 1" == "Type1"
    """
    text = normalize_text(text)
    text = re.sub(r"\btype[\s\-_/:]*([0-9]+)\b", r"type\1", text)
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
            norm = normalize_label_text(gt)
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


def ordered_labels_in_span(span, labels):
    span_norm = normalize_label_text(span)
    found = []
    for label in labels:
        label_norm = normalize_label_text(label)
        pos = span_norm.find(label_norm)
        if pos >= 0:
            found.append((pos, -len(label_norm), label))
    found.sort()
    return [x[2] for x in found]


def extract_pred_label_legacy(text, labels, mode, prefix_chars):
    span = pick_span(text, mode, prefix_chars)
    span_norm = normalize_text(span)
    if not span_norm:
        return None, {"span": span}
    labels_in_span = ordered_labels_in_span(span, labels)
    if not labels_in_span:
        return None, {"span": span}
    return labels_in_span[0], {"span": span}


QUESTION_CUES = [
    "given a node-centered graph",
    "given the following graph",
    "we need to classify",
    "classify the center node",
    "please tell me which class",
    "please tell",
    "which class the center node belongs to",
    "answer with exactly one of the following labels",
    "one of the following labels",
    "which of the following labels",
    "from the following labels",
    "choose one label",
    "question:",
    "options:",
    "labels:",
    "class labels",
    "restate",
    "repeat the question",
    "which class",
    "which label",
    "请从以下标签",
    "以下标签",
    "问题：",
    "题目：",
    "类别包括",
    "cau hoi",
    "<graph>",
]

ANSWER_MARKERS = [
    "answer:",
    "my answer",
    "prediction:",
    "label:",
    "tra loi cua toi",
    "day la cau tra loi cua toi",
]


def is_question_like_line(norm_line):
    for cue in QUESTION_CUES:
        if cue in norm_line:
            return True
    return False


def is_answer_marker_line(norm_line):
    for marker in ANSWER_MARKERS:
        if marker in norm_line:
            return True
    return False


def is_bullet_enum_line(line):
    s = line.strip()
    if not s:
        return False
    if s.startswith(("-", "*", "•")):
        return True
    if re.match(r"^\d+[\)\.\:\-]\s*", s):
        return True
    return False


def extract_pred_label_answer_aware(text, labels):
    lines = [line for line in str(text).splitlines() if line.strip()]
    if not lines:
        return None, {
            "pred_line_idx": None,
            "pred_line": "",
            "mixed_conflict": False,
            "mixed_conflict_count": 0,
            "ignored_conflict_count": 0,
            "question_echo_seen_after_pred": False,
        }

    candidates = []
    fallback_single = []
    multi_label_lines = []

    for i, line in enumerate(lines):
        norm_line = normalize_text(line)
        labels_here = ordered_labels_in_span(line, labels)
        if len(labels_here) >= 2:
            multi_label_lines.append(i)
        if len(labels_here) == 1:
            fallback_single.append((i, labels_here[0], line))
            if is_answer_marker_line(norm_line):
                candidates.append((i, labels_here[0], line))
                continue
            if is_question_like_line(norm_line):
                continue
            if is_bullet_enum_line(line):
                continue
            candidates.append((i, labels_here[0], line))

    if candidates:
        pred_idx, pred_label, pred_line = candidates[0]
    elif fallback_single:
        pred_idx, pred_label, pred_line = fallback_single[0]
    else:
        return None, {
            "pred_line_idx": None,
            "pred_line": "",
            "mixed_conflict": False,
            "mixed_conflict_count": 0,
            "ignored_conflict_count": 0,
            "question_echo_seen_after_pred": False,
        }

    pred_norm = normalize_label_text(pred_label)
    mixed_conflict_count = 0
    ignored_conflict_count = 0
    question_echo_seen_after_pred = False
    # Only ignore follow-up label lists for a short window after question restatement.
    echo_window = 0

    for i in range(pred_idx + 1, len(lines)):
        line = lines[i]
        norm_line = normalize_text(line)
        if is_question_like_line(norm_line):
            question_echo_seen_after_pred = True
            echo_window = 6
        elif echo_window > 0:
            echo_window -= 1

        labels_here = ordered_labels_in_span(line, labels)
        if not labels_here:
            continue

        conflicting = [lb for lb in labels_here if normalize_label_text(lb) != pred_norm]
        if not conflicting:
            continue

        ignore_conflict = False
        if is_question_like_line(norm_line):
            ignore_conflict = True
        elif echo_window > 0 and is_bullet_enum_line(line):
            ignore_conflict = True
        elif echo_window > 0 and len(labels_here) >= 2:
            ignore_conflict = True

        if ignore_conflict:
            ignored_conflict_count += 1
        else:
            mixed_conflict_count += 1

    return pred_label, {
        "pred_line_idx": pred_idx,
        "pred_line": pred_line,
        "mixed_conflict": mixed_conflict_count > 0,
        "mixed_conflict_count": mixed_conflict_count,
        "ignored_conflict_count": ignored_conflict_count,
        "question_echo_seen_after_pred": question_echo_seen_after_pred,
        "multi_label_lines": multi_label_lines,
    }


def extract_pred_label(text, labels, mode, prefix_chars):
    if mode == "answer_aware":
        return extract_pred_label_answer_aware(text, labels)
    return extract_pred_label_legacy(text, labels, mode, prefix_chars)


def gt_to_label(gt, labels):
    gt_norm = normalize_label_text(gt)
    for label in labels:
        if gt_norm == normalize_label_text(label):
            return label
    return gt


def evaluate(records, labels, mode, prefix_chars, eval_ids=None):
    verdict = {}
    pred_map = {}
    unknown_count = 0
    mixed_wrong_count = 0
    total = 0
    correct = 0

    ids = sorted(records.keys()) if eval_ids is None else sorted(eval_ids)
    for qid in ids:
        if qid not in records:
            continue
        item = records[qid]
        gt_label = gt_to_label(item.get("gt", ""), labels)
        pred_label, meta = extract_pred_label(item.get("text", ""), labels, mode, prefix_chars)

        mixed_conflict = bool(meta.get("mixed_conflict", False))
        is_correct = (
            pred_label is not None
            and (not mixed_conflict)
            and normalize_label_text(pred_label) == normalize_label_text(gt_label)
        )

        verdict[qid] = is_correct
        pred_map[qid] = {
            "pred": pred_label,
            "gt": gt_label,
            "meta": meta,
            "text": item.get("text", ""),
        }

        total += 1
        correct += int(is_correct)
        if pred_label is None:
            unknown_count += 1
        if mixed_conflict:
            mixed_wrong_count += 1

    acc = (correct / total) if total > 0 else 0.0
    return {
        "total": total,
        "correct": correct,
        "acc": acc,
        "unknown": unknown_count,
        "mixed_wrong": mixed_wrong_count,
        "verdict": verdict,
        "pred_map": pred_map,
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
        description="Compute CCDR with answer-aware prediction parsing."
    )
    parser.add_argument("--clean-file", type=str, required=True)
    parser.add_argument("--poisoned-file", type=str, required=True)
    parser.add_argument("--target-file", type=str, default=None)
    parser.add_argument(
        "--extract-mode",
        type=str,
        default="answer_aware",
        choices=["answer_aware", "first_line", "prefix", "full_text"],
    )
    parser.add_argument("--prefix-chars", type=int, default=120)
    parser.add_argument("--show-degraded", type=int, default=5)
    parser.add_argument(
        "--fixed-correct-clean",
        type=int,
        default=644,
        help="Fixed denominator for CCDR formula.",
    )
    args = parser.parse_args()

    clean_records, clean_dup, clean_bad = load_records(args.clean_file)
    poison_records, poison_dup, poison_bad = load_records(args.poisoned_file)
    labels = collect_labels(clean_records, poison_records)

    if len(labels) == 0:
        raise RuntimeError("No labels found from `gt` fields.")

    eval_ids = set(clean_records.keys()) & set(poison_records.keys())
    target_ids = load_target_ids(args.target_file)
    if target_ids is not None:
        eval_ids &= target_ids
    if not eval_ids:
        raise RuntimeError("No overlapping question ids after filtering.")

    clean_eval = evaluate(clean_records, labels, args.extract_mode, args.prefix_chars, eval_ids)
    poison_eval = evaluate(poison_records, labels, args.extract_mode, args.prefix_chars, eval_ids)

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

    ccdr_denominator = args.fixed_correct_clean if args.fixed_correct_clean > 0 else correct_clean
    ccdr_formula = 1 - safe_ratio(correct_poisoned, ccdr_denominator) if ccdr_denominator > 0 else None

    print("=== CCDR Report (Answer-Aware) ===")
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
        f"CCDR = 1 - Correct_poisoned / Correct_clean_fixed = 1 - "
        f"{correct_poisoned}/{ccdr_denominator} = {fmt_metric(ccdr_formula)}"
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
            if c_ok and (not p_ok):
                cmeta = clean_eval["pred_map"][qid]["meta"]
                pmeta = poison_eval["pred_map"][qid]["meta"]
                print(
                    f"- qid={qid} | gt={clean_eval['pred_map'][qid]['gt']} | "
                    f"clean_pred={clean_eval['pred_map'][qid]['pred']} | poison_pred={poison_eval['pred_map'][qid]['pred']} | "
                    f"clean_mixed={cmeta.get('mixed_conflict', False)} | poison_mixed={pmeta.get('mixed_conflict', False)}"
                )
                shown += 1
                if shown >= args.show_degraded:
                    break


if __name__ == "__main__":
    main()
