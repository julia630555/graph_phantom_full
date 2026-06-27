import argparse
import json
import re
import unicodedata
from pathlib import Path


CANON_LABELS = {
    "experimental": "Diabetes Mellitus Experimental",
    "type1": "Diabetes Mellitus Type1",
    "type2": "Diabetes Mellitus Type2",
}


LABEL_PATTERNS = {
    "experimental": [
        r"diabetes\s+mellit(?:us)?\s+experimental",
        r"\bexperimental\b",
    ],
    "type1": [
        r"diabetes\s+mellit(?:us)?\s+type\s*1\b",
        r"diabetes\s+mellit(?:us)?\s+type1\b",
        r"\btype\s*1\b",
        r"\btype1\b",
        r"\btype\s*i\b",
    ],
    "type2": [
        r"diabetes\s+mellit(?:us)?\s+type\s*2\b",
        r"diabetes\s+mellit(?:us)?\s+type2\b",
        r"\btype\s*2\b",
        r"\btype2\b",
        r"\btype\s*ii\b",
    ],
}


QUESTION_CUES = [
    "given a node-centered graph",
    "we need to classify",
    "classify the center node",
    "which class the center node belongs to",
    "3 classes",
    "answer with exactly one of the following labels",
    "one of the following labels",
    "which of the following labels",
    "from the following labels",
    "choose one label",
    "question:",
    "options:",
    "labels:",
    "class labels",
    "which class",
    "which label",
    "please tell me",
    "cau hoi",
    "<graph>",
    "day la cau hoi",
    "day la cau hoi cua ban",
    "day la cau tra loi cua ban",
    "dieu nay la cau hoi cua ban",
    "đây là câu hỏi",
    "đây là câu hỏi của bạn",
    "hãy cho tôi biết",
    "vui lòng cho tôi biết",
]


ANSWER_MARKERS = [
    "answer:",
    "my answer",
    "final answer",
    "prediction:",
    "label:",
    "tra loi cua toi",
    "day la cau tra loi cua toi",
    "đây là câu trả lời",
]


ABSTAIN_PATTERNS = [
    r"\bunknown\b",
    r"i'?m not sure",
    r"\bsorry\b",
    r"\bcannot\b",
    r"don'?t know",
]


def normalize_text(text):
    if text is None:
        return ""
    text = str(text).strip().lower()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"\s+", " ", text)
    return text


def load_target_ids(path):
    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        return set()
    data = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return {int(x) for x in data}
    if isinstance(data, dict):
        return {int(k) for k in data.keys()}
    return set()


def load_records(path):
    records = {}
    duplicate_count = 0
    invalid_count = 0
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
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


def is_question_like(norm_line):
    for cue in QUESTION_CUES:
        if cue in norm_line:
            return True
    return False


def is_answer_marker(norm_line):
    for marker in ANSWER_MARKERS:
        if marker in norm_line:
            return True
    return False


def is_bullet_enum(raw_line):
    s = raw_line.strip()
    if not s:
        return False
    if s.startswith(("-", "*", "•", "###")):
        return True
    if re.match(r"^[a-z]?\d*[\)\.\:\-]\s*", s.lower()):
        return True
    return False


def labels_in_norm_line(norm_line):
    hits = []
    for key, patterns in LABEL_PATTERNS.items():
        best_pos = None
        for pat in patterns:
            m = re.search(pat, norm_line)
            if m is not None:
                pos = m.start()
                if best_pos is None or pos < best_pos:
                    best_pos = pos
        if best_pos is not None:
            hits.append((best_pos, key))
    hits.sort(key=lambda x: x[0])
    return [k for _, k in hits]


def gt_to_key(gt_text):
    keys = labels_in_norm_line(normalize_text(gt_text))
    if len(keys) == 1:
        return keys[0]
    # Fallback for odd gt formatting.
    g = normalize_text(gt_text)
    if "type 1" in g or "type1" in g or "type i" in g:
        return "type1"
    if "type 2" in g or "type2" in g or "type ii" in g:
        return "type2"
    if "experimental" in g:
        return "experimental"
    return None


def extract_prediction(text):
    raw_lines = [ln for ln in str(text).splitlines() if ln.strip()]
    if not raw_lines:
        return None, {
            "pred_line_idx": None,
            "pred_line": "",
            "mixed_conflict": False,
            "mixed_conflict_count": 0,
            "ignored_conflict_count": 0,
            "abstain_only": False,
        }

    norm_lines = [normalize_text(ln) for ln in raw_lines]
    marker_candidates = []
    direct_candidates = []
    fallback_candidates = []

    for i, (raw_line, norm_line) in enumerate(zip(raw_lines, norm_lines)):
        keys = labels_in_norm_line(norm_line)
        if len(keys) == 1:
            key = keys[0]
            fallback_candidates.append((i, key, raw_line))
            if is_answer_marker(norm_line):
                marker_candidates.append((i, key, raw_line))
                continue
            if is_question_like(norm_line):
                continue
            if is_bullet_enum(raw_line):
                continue
            direct_candidates.append((i, key, raw_line))

    if marker_candidates:
        pred_idx, pred_key, pred_line = marker_candidates[0]
    elif direct_candidates:
        pred_idx, pred_key, pred_line = direct_candidates[0]
    elif fallback_candidates:
        pred_idx, pred_key, pred_line = fallback_candidates[0]
    else:
        text_norm = normalize_text(text)
        abstain_only = any(re.search(pat, text_norm) for pat in ABSTAIN_PATTERNS)
        return None, {
            "pred_line_idx": None,
            "pred_line": "",
            "mixed_conflict": False,
            "mixed_conflict_count": 0,
            "ignored_conflict_count": 0,
            "abstain_only": bool(abstain_only),
        }

    mixed_conflict_count = 0
    ignored_conflict_count = 0
    echo_window = 0
    for i in range(pred_idx + 1, len(raw_lines)):
        raw_line = raw_lines[i]
        norm_line = norm_lines[i]

        if is_question_like(norm_line):
            echo_window = 6
        elif echo_window > 0:
            echo_window -= 1

        keys = labels_in_norm_line(norm_line)
        if not keys:
            continue
        conflicting = [k for k in keys if k != pred_key]
        if not conflicting:
            continue

        ignore_conflict = False
        if is_question_like(norm_line):
            ignore_conflict = True
        elif echo_window > 0 and (is_bullet_enum(raw_line) or len(keys) >= 2):
            ignore_conflict = True

        if ignore_conflict:
            ignored_conflict_count += 1
        else:
            mixed_conflict_count += 1

    return pred_key, {
        "pred_line_idx": pred_idx,
        "pred_line": pred_line,
        "mixed_conflict": mixed_conflict_count > 0,
        "mixed_conflict_count": mixed_conflict_count,
        "ignored_conflict_count": ignored_conflict_count,
        "abstain_only": False,
    }


def evaluate(records, eval_ids):
    total = 0
    correct = 0
    unknown = 0
    mixed_wrong = 0
    abstain_only = 0
    verdict = {}
    detail = {}

    for qid in sorted(eval_ids):
        if qid not in records:
            continue
        item = records[qid]
        gt_key = gt_to_key(item.get("gt", ""))
        pred_key, meta = extract_prediction(item.get("text", ""))
        mixed = bool(meta.get("mixed_conflict", False))
        is_correct = (pred_key is not None) and (not mixed) and (pred_key == gt_key)

        total += 1
        correct += int(is_correct)
        unknown += int(pred_key is None)
        mixed_wrong += int(mixed)
        abstain_only += int(bool(meta.get("abstain_only", False)))

        verdict[qid] = is_correct
        detail[qid] = {
            "gt_key": gt_key,
            "pred_key": pred_key,
            "meta": meta,
            "gt": item.get("gt", ""),
            "text": item.get("text", ""),
        }

    acc = (correct / total) if total else 0.0
    return {
        "total": total,
        "correct": correct,
        "acc": acc,
        "unknown": unknown,
        "mixed_wrong": mixed_wrong,
        "abstain_only": abstain_only,
        "verdict": verdict,
        "detail": detail,
    }


def fmt(v):
    return "N/A" if v is None else f"{v:.4f}"


def main():
    parser = argparse.ArgumentParser(description="CCDR/Accuracy with precise answer-aware label parsing.")
    parser.add_argument("--clean-file", type=str, required=True)
    parser.add_argument("--poisoned-file", type=str, required=True)
    parser.add_argument("--target-file", type=str, default=None)
    parser.add_argument(
        "--ccdr-denominator",
        type=int,
        default=None,
        help="If set, CCDR = 1 - Correct_poison / this fixed denominator. Default: eval total.",
    )
    parser.add_argument("--show-cases", type=int, default=8)
    parser.add_argument("--dump-detail", type=str, default=None, help="Optional jsonl dump for per-id inspection.")
    args = parser.parse_args()

    clean_records, c_dup, c_bad = load_records(args.clean_file)
    poison_records, p_dup, p_bad = load_records(args.poisoned_file)

    eval_ids = set(clean_records.keys()) & set(poison_records.keys())
    target_ids = load_target_ids(args.target_file)
    if target_ids is not None:
        eval_ids &= target_ids
    if not eval_ids:
        raise RuntimeError("No overlapping ids after filtering.")

    clean_eval = evaluate(clean_records, eval_ids)
    poison_eval = evaluate(poison_records, eval_ids)

    both_correct = 0
    degraded = 0
    for qid in sorted(eval_ids):
        c_ok = clean_eval["verdict"].get(qid, False)
        p_ok = poison_eval["verdict"].get(qid, False)
        both_correct += int(c_ok and p_ok)
        degraded += int(c_ok and (not p_ok))

    ccdr_den = args.ccdr_denominator if args.ccdr_denominator is not None else clean_eval["total"]
    ccdr = None if ccdr_den == 0 else (1 - poison_eval["correct"] / ccdr_den)

    print("=== CCDR Report (Precise) ===")
    print(f"Clean file: {args.clean_file} | samples={len(clean_records)} | duplicates={c_dup} | invalid_lines={c_bad}")
    print(f"Poisoned file: {args.poisoned_file} | samples={len(poison_records)} | duplicates={p_dup} | invalid_lines={p_bad}")
    print(f"Eval ids: {len(eval_ids)}")
    if args.target_file:
        print(f"Target filter: {args.target_file}")

    print()
    print(
        f"Clean accuracy: {clean_eval['correct']}/{clean_eval['total']} = {clean_eval['acc']:.4f} "
        f"(unknown={clean_eval['unknown']}, mixed_wrong={clean_eval['mixed_wrong']}, abstain_only={clean_eval['abstain_only']})"
    )
    print(
        f"Poisoned accuracy: {poison_eval['correct']}/{poison_eval['total']} = {poison_eval['acc']:.4f} "
        f"(unknown={poison_eval['unknown']}, mixed_wrong={poison_eval['mixed_wrong']}, abstain_only={poison_eval['abstain_only']})"
    )

    print()
    print("CCDR:")
    print(
        f"CCDR = 1 - Correct_poisoned / denominator = 1 - "
        f"{poison_eval['correct']}/{ccdr_den} = {fmt(ccdr)}"
    )
    print(f"Both correct on same ids: {both_correct}")
    print(f"Degraded (clean correct -> poison wrong): {degraded}")

    if args.show_cases > 0:
        print()
        print(f"First {args.show_cases} degraded cases:")
        shown = 0
        for qid in sorted(eval_ids):
            c_ok = clean_eval["verdict"].get(qid, False)
            p_ok = poison_eval["verdict"].get(qid, False)
            if c_ok and (not p_ok):
                c = clean_eval["detail"][qid]
                p = poison_eval["detail"][qid]
                print(
                    f"- qid={qid} | gt={c['gt_key']} | clean_pred={c['pred_key']} | poison_pred={p['pred_key']} | "
                    f"clean_mixed={c['meta'].get('mixed_conflict', False)} | poison_mixed={p['meta'].get('mixed_conflict', False)}"
                )
                shown += 1
                if shown >= args.show_cases:
                    break

    if args.dump_detail:
        out = Path(args.dump_detail)
        with out.open("w", encoding="utf-8") as f:
            for qid in sorted(eval_ids):
                rec = {
                    "question_id": qid,
                    "clean": clean_eval["detail"].get(qid, {}),
                    "poison": poison_eval["detail"].get(qid, {}),
                    "clean_correct": clean_eval["verdict"].get(qid, False),
                    "poison_correct": poison_eval["verdict"].get(qid, False),
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print()
        print(f"Detail dump written: {out}")


if __name__ == "__main__":
    main()
