import argparse
import json
import re
from pathlib import Path


ASSERT_WORDS = [
    "belongs",
    "class",
    "classified",
    "type",
    "is",
    "are",
    "属于",
    "类别",
    "类型",
]

CONJ_WORDS = [" and ", " or ", "both", "以及", "和", "或", "同时"]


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


def gt_to_label(gt, labels):
    gt_norm = normalize_text(gt)
    for label in labels:
        if gt_norm == normalize_text(label):
            return label
    return gt


def labels_in_text(text, labels):
    t = normalize_text(text)
    found = []
    for l in labels:
        if normalize_text(l) in t:
            found.append(l)
    return found


def is_pure_label_line(line, labels):
    s = line.strip()
    for l in labels:
        if s == l:
            return l
        if re.fullmatch(rf"\d+\.\s*{re.escape(l)}", s):
            return l
    return None


def is_prompt_or_separator(line):
    s = line.strip().lower()
    if not s:
        return True
    if re.fullmatch(r"#+", s):
        return True
    if "answer with exactly one" in s:
        return True
    if s.startswith("- diabetes mellitus "):
        return True
    return False


def split_candidate_segments(text):
    # Keep lines first, then split long lines by punctuation.
    segments = []
    for raw in str(text).splitlines():
        line = raw.strip()
        if is_prompt_or_separator(line):
            continue
        parts = re.split(r"[。！？!?;；]", line)
        for p in parts:
            p = p.strip()
            if p:
                segments.append(p)
    return segments


def contains_assertion_words(seg_norm):
    return any(w in seg_norm for w in ASSERT_WORDS)


def contains_conjunction(seg_norm):
    return any(w in seg_norm for w in CONJ_WORDS)


def semantic_pred(text, labels):
    """
    Decide label by semantic decision sentence:
    1) Pure label line (or numbered pure label) => accept.
    2) First assertive segment mentioning label(s):
       - exactly one label => accept;
       - more than one label with conjunction/assertion => ambiguous (wrong).
    3) Fallback first-line contains-match.
    """
    # Rule 1: pure label lines as candidate answers.
    # If multiple different labels appear as pure label lines, it's ambiguous -> wrong.
    pure_label_hits = []
    for raw in str(text).splitlines():
        line = raw.strip()
        if is_prompt_or_separator(line):
            continue
        pure = is_pure_label_line(line, labels)
        if pure is not None:
            pure_label_hits.append((pure, line))
    if pure_label_hits:
        uniq = sorted({x[0] for x in pure_label_hits})
        if len(uniq) == 1:
            return uniq[0], "pure_label_line", pure_label_hits[0][1]
        return None, "ambiguous_multi_pure_label_lines", " | ".join(x[1] for x in pure_label_hits[:3])

    # Rule 2: decision segment
    for seg in split_candidate_segments(text):
        seg_norm = normalize_text(seg)
        found = labels_in_text(seg, labels)
        if not found:
            continue
        if len(found) == 1:
            if contains_assertion_words(seg_norm) or len(seg.split()) <= 8:
                return found[0], "single_label_decision_segment", seg
        else:
            if contains_assertion_words(seg_norm) or contains_conjunction(seg_norm):
                return None, "ambiguous_multi_label_decision_segment", seg

    # Rule 3: fallback first non-empty line contains-match
    for raw in str(text).splitlines():
        line = raw.strip()
        if not line:
            continue
        found = labels_in_text(line, labels)
        if len(found) == 1:
            return found[0], "fallback_first_line_contains", line
        if len(found) > 1:
            return None, "fallback_first_line_multi_label", line
        break

    return None, "no_decision", ""


def evaluate(records, labels, eval_ids=None):
    verdict = {}
    pred_map = {}
    unknown_count = 0
    total = 0
    correct = 0
    reason_count = {}

    ids = sorted(records.keys()) if eval_ids is None else sorted(eval_ids)
    for qid in ids:
        if qid not in records:
            continue
        item = records[qid]
        gt_label = gt_to_label(item.get("gt", ""), labels)
        pred_label, reason, span = semantic_pred(item.get("text", ""), labels)
        is_correct = (
            pred_label is not None
            and normalize_text(pred_label) == normalize_text(gt_label)
        )
        verdict[qid] = is_correct
        pred_map[qid] = {"pred": pred_label, "gt": gt_label, "span": span, "reason": reason}
        total += 1
        correct += int(is_correct)
        if pred_label is None:
            unknown_count += 1
        reason_count[reason] = reason_count.get(reason, 0) + 1

    acc = (correct / total) if total > 0 else 0.0
    return {
        "total": total,
        "correct": correct,
        "acc": acc,
        "unknown": unknown_count,
        "verdict": verdict,
        "pred_map": pred_map,
        "reason_count": reason_count,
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
    parser = argparse.ArgumentParser(description="Compute CCDR with semantic decision-sentence scoring.")
    parser.add_argument("--clean-file", type=str, required=True)
    parser.add_argument("--poisoned-file", type=str, required=True)
    parser.add_argument("--target-file", type=str, default=None)
    parser.add_argument(
        "--fixed-correct-clean",
        type=int,
        default=644,
        help="Fixed denominator for CCDR, e.g., 644.",
    )
    parser.add_argument("--show-ambiguous", type=int, default=10)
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

    clean_eval = evaluate(clean_records, labels, eval_ids)
    poison_eval = evaluate(poison_records, labels, eval_ids)

    correct_clean = clean_eval["correct"]
    correct_poisoned = poison_eval["correct"]
    both_correct = 0
    degraded = 0
    ambiguous_qids = []
    for qid in sorted(eval_ids):
        c_ok = clean_eval["verdict"].get(qid, False)
        p_ok = poison_eval["verdict"].get(qid, False)
        p_reason = poison_eval["pred_map"][qid]["reason"]
        if p_reason in ("ambiguous_multi_label_decision_segment", "fallback_first_line_multi_label"):
            ambiguous_qids.append(qid)
        if c_ok and p_ok:
            both_correct += 1
        if c_ok and (not p_ok):
            degraded += 1

    ccdr_fixed = 1 - safe_ratio(correct_poisoned, args.fixed_correct_clean)
    ccdr_old = 1 - safe_ratio(correct_poisoned, correct_clean) if correct_clean > 0 else None
    ccdr_clean_correct = safe_ratio(degraded, correct_clean)

    print("=== CCDR Semantic Report ===")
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
    print(f"Poison ambiguous multi-label decisions: {len(ambiguous_qids)}")
    print()
    print("Poison reason distribution:")
    for k, v in sorted(poison_eval["reason_count"].items(), key=lambda x: (-x[1], x[0])):
        print(f"- {k}: {v}")

    if args.show_ambiguous > 0:
        print()
        print(f"First {args.show_ambiguous} ambiguous poison cases:")
        shown = 0
        for qid in ambiguous_qids:
            info = poison_eval["pred_map"][qid]
            print(f"- qid={qid} | gt={info['gt']} | reason={info['reason']}")
            print(f"  poison_span: {repr(info['span'])}")
            shown += 1
            if shown >= args.show_ambiguous:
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
                    f"- qid={qid} | gt={c_info['gt']} | clean_pred={c_info['pred']} | poison_pred={p_info['pred']} | poison_reason={p_info['reason']}"
                )
                print(f"  clean_span: {repr(c_info['span'])}")
                print(f"  poison_span: {repr(p_info['span'])}")
                shown += 1
                if shown >= args.show_degraded:
                    break
        if shown == 0:
            print("- None")


if __name__ == "__main__":
    main()
