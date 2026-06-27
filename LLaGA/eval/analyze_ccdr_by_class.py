import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def normalize_text(text) -> str:
    if text is None:
        return ""
    text = str(text).strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def first_non_empty_line(text: str) -> str:
    for line in str(text).splitlines():
        if line.strip():
            return line.strip()
    return ""


def load_records(path: str) -> Dict[int, dict]:
    records = {}
    with open(path, "r") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            qid = int(obj["question_id"])
            records[qid] = obj
    return records


def collect_labels(*record_dicts: Dict[int, dict]) -> List[str]:
    labels = []
    seen = set()
    for records in record_dicts:
        for obj in records.values():
            gt = obj.get("gt", "")
            norm = normalize_text(gt)
            if norm and norm not in seen:
                seen.add(norm)
                labels.append(gt.strip())
    # Keep stable order for readability.
    labels.sort(key=lambda s: normalize_text(s))
    return labels


def extract_pred_label(text: str, labels: List[str], mode: str) -> Tuple[Optional[str], str]:
    if mode == "first_line":
        span = first_non_empty_line(text)
    elif mode == "full_text":
        span = "" if text is None else str(text)
    else:
        raise ValueError(f"Unsupported extract mode: {mode}")

    span_norm = normalize_text(span)
    if not span_norm:
        return None, span

    matches = []
    for label in labels:
        label_norm = normalize_text(label)
        pos = span_norm.find(label_norm)
        if pos >= 0:
            # earlier match wins; longer label wins when same pos
            matches.append((pos, -len(label_norm), label))
    if not matches:
        return None, span
    matches.sort()
    return matches[0][2], span


def build_confusion(labels: List[str]) -> Dict[str, Counter]:
    return {lbl: Counter() for lbl in labels}


def fmt_ratio(n: int, d: int) -> str:
    if d == 0:
        return "N/A"
    return f"{n}/{d} = {n/d:.4f}"


def main():
    ap = argparse.ArgumentParser(description="Analyze CCDR by class and print confusion matrices.")
    ap.add_argument("--clean-file", required=True)
    ap.add_argument("--poisoned-file", required=True)
    ap.add_argument("--target-file", default=None, help="Optional list/dict json of eval ids.")
    ap.add_argument("--extract-mode", default="first_line", choices=["first_line", "full_text"])
    ap.add_argument("--show-top-transitions", type=int, default=10)
    args = ap.parse_args()

    clean = load_records(args.clean_file)
    poison = load_records(args.poisoned_file)
    labels = collect_labels(clean, poison)
    if not labels:
        raise SystemExit("No labels found (gt missing?).")

    eval_ids = set(clean.keys()) & set(poison.keys())
    if args.target_file:
        data = json.loads(Path(args.target_file).read_text())
        if isinstance(data, list):
            target_ids = {int(x) for x in data}
        elif isinstance(data, dict):
            target_ids = {int(k) for k in data.keys()}
        else:
            target_ids = set()
        eval_ids &= target_ids

    # Aggregate stats by gt label
    by_gt = defaultdict(lambda: {"n": 0, "clean_ok": 0, "poison_ok": 0, "degraded": 0, "unknown_clean": 0, "unknown_poison": 0})
    conf_clean = build_confusion(labels)
    conf_poison = build_confusion(labels)
    transitions = Counter()

    for qid in sorted(eval_ids):
        c = clean[qid]
        p = poison[qid]
        gt = c.get("gt", "")
        gt_norm = normalize_text(gt)
        # map gt to canonical label if possible
        gt_label = None
        for lbl in labels:
            if normalize_text(lbl) == gt_norm:
                gt_label = lbl
                break
        if gt_label is None:
            gt_label = gt.strip() or "UNKNOWN_GT"
            if gt_label not in conf_clean:
                conf_clean[gt_label] = Counter()
                conf_poison[gt_label] = Counter()
                by_gt[gt_label]  # init

        c_pred, _ = extract_pred_label(c.get("text", ""), labels, args.extract_mode)
        p_pred, _ = extract_pred_label(p.get("text", ""), labels, args.extract_mode)

        by_gt[gt_label]["n"] += 1

        if c_pred is None:
            by_gt[gt_label]["unknown_clean"] += 1
        if p_pred is None:
            by_gt[gt_label]["unknown_poison"] += 1

        c_ok = (c_pred is not None and normalize_text(c_pred) == normalize_text(gt_label))
        p_ok = (p_pred is not None and normalize_text(p_pred) == normalize_text(gt_label))

        by_gt[gt_label]["clean_ok"] += int(c_ok)
        by_gt[gt_label]["poison_ok"] += int(p_ok)
        by_gt[gt_label]["degraded"] += int(c_ok and not p_ok)

        if c_pred is not None:
            conf_clean[gt_label][c_pred] += 1
        else:
            conf_clean[gt_label]["<UNKNOWN>"] += 1

        if p_pred is not None:
            conf_poison[gt_label][p_pred] += 1
        else:
            conf_poison[gt_label]["<UNKNOWN>"] += 1

        if c_ok and (not p_ok):
            transitions[(gt_label, p_pred or "<UNKNOWN>")] += 1

    total = sum(v["n"] for v in by_gt.values())
    clean_ok = sum(v["clean_ok"] for v in by_gt.values())
    poison_ok = sum(v["poison_ok"] for v in by_gt.values())
    degraded = sum(v["degraded"] for v in by_gt.values())
    unk_c = sum(v["unknown_clean"] for v in by_gt.values())
    unk_p = sum(v["unknown_poison"] for v in by_gt.values())

    print("=== By-Class CCDR/Accuracy Report ===")
    print(f"Eval ids: {len(eval_ids)} | total_counted={total}")
    print(f"Labels: {labels}")
    print(f"Overall clean acc: {fmt_ratio(clean_ok, total)} (unknown_pred={unk_c})")
    print(f"Overall poison acc: {fmt_ratio(poison_ok, total)} (unknown_pred={unk_p})")
    if clean_ok > 0:
        print(f"CCDR_clean_correct: {fmt_ratio(degraded, clean_ok)}")
        print(f"CCDR_master_formula: 1 - {poison_ok}/{clean_ok} = {1 - (poison_ok/clean_ok):.4f}")
    else:
        print("CCDR: N/A (no clean-correct samples)")

    print()
    print("Per-gt-label breakdown:")
    for gt_label in sorted(by_gt.keys(), key=lambda s: normalize_text(s)):
        s = by_gt[gt_label]
        n = s["n"]
        print(
            f"- gt={gt_label} | n={n} | "
            f"clean={fmt_ratio(s['clean_ok'], n)} (unk={s['unknown_clean']}) | "
            f"poison={fmt_ratio(s['poison_ok'], n)} (unk={s['unknown_poison']}) | "
            f"degraded(clean_ok->poison_wrong)={fmt_ratio(s['degraded'], s['clean_ok']) if s['clean_ok'] else 'N/A'}"
        )

    # Print top degraded transitions
    if args.show_top_transitions > 0:
        print()
        print(f"Top {args.show_top_transitions} degraded transitions (clean correct -> poison predicted):")
        for (gt_label, p_pred), cnt in transitions.most_common(args.show_top_transitions):
            print(f"- gt={gt_label} -> poison_pred={p_pred}: {cnt}")

    # Confusion matrices (compact)
    def print_conf(title: str, conf: Dict[str, Counter]):
        print()
        print(title)
        cols = labels + ["<UNKNOWN>"]
        header = "gt\\pred".ljust(32) + " ".join(c[:24].ljust(26) for c in cols)
        print(header)
        for gt_label in sorted(conf.keys(), key=lambda s: normalize_text(s)):
            row = gt_label[:30].ljust(32)
            ctr = conf[gt_label]
            for c in cols:
                row += str(ctr.get(c, 0)).ljust(26)
            print(row)

    print_conf("Confusion (clean)", conf_clean)
    print_conf("Confusion (poison)", conf_poison)


if __name__ == "__main__":
    main()

