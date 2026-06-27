#!/usr/bin/env python3
"""Extract model-specific hard ids from GraphGPT eval outputs.

Hard definition:
  hard = samples whose predicted label != ground-truth label.

Inputs:
  1) prompting JSON used by run_graphgpt.py (contains id + conversations with GT)
  2) prediction directory (JSON files written by run_graphgpt.py)
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


PUBMED_LABEL_STYLES = {
    "llaga": {
        "experimental": "Diabetes Mellitus Experimental",
        "type1": "Diabetes Mellitus Type1",
        "type2": "Diabetes Mellitus Type2",
    },
    "graphgpt": {
        "experimental": "Experimentally induced diabetes",
        "type1": "Type 1 diabetes",
        "type2": "Type 2 diabetes",
    },
}

PUBMED_PATTERNS = {
    "experimental": [
        r"diabetes\s+mellitus\s+experimental",
        r"experimentally\s+induced\s+diabetes",
        r"\bexperimental\b",
    ],
    "type1": [
        r"diabetes\s+mellitus\s+type\s*1\b",
        r"\btype\s*1\s+diabetes\b",
        r"\btype\s*1\b",
        r"\btype1\b",
        r"\btype\s*i\b",
        r"\btype\s*one\b",
    ],
    "type2": [
        r"diabetes\s+mellitus\s+type\s*2\b",
        r"\btype\s*2\s+diabetes\b",
        r"\btype\s*2\b",
        r"\btype2\b",
        r"\btype\s*ii\b",
        r"\btype\s*two\b",
    ],
}

# Match the official GraphGPT arxiv metric behavior (`r"cs\.[A-Z]{2}"`):
# take the first two letters after cs. so variants like cs.HCI map to cs.HC.
ARXIV_CODE_RE = re.compile(r"cs\.[A-Z]{2}")


def normalize_text(text: Optional[str]) -> str:
    if text is None:
        return ""
    text = str(text).strip().lower()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"[_\\/:-]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def normalize_label_text(text: Optional[str]) -> str:
    text = normalize_text(text)
    text = re.sub(r"\btype[\s\-_/:]*one\b", "type1", text)
    text = re.sub(r"\btype[\s\-_/:]*two\b", "type2", text)
    text = re.sub(r"\btype[\s\-_/:]*i\b", "type1", text)
    text = re.sub(r"\btype[\s\-_/:]*ii\b", "type2", text)
    text = re.sub(r"\btype[\s\-_/:]*([0-9]+)\b", r"type\1", text)
    return text


def parse_question_id(sample_id: Optional[str]) -> Optional[int]:
    if sample_id is None:
        return None
    s = str(sample_id)
    toks = s.split("_")
    for tok in reversed(toks):
        if tok.isdigit():
            return int(tok)
    return None


def ordered_generic_hits(text: str, labels: Iterable[str]) -> List[Tuple[int, int, str]]:
    s = normalize_label_text(text)
    hits: List[Tuple[int, int, str]] = []
    for label in labels:
        label_norm = normalize_label_text(label)
        if not label_norm:
            continue
        for m in re.finditer(re.escape(label_norm), s):
            # Prefer earlier hit; tie-break by longer match.
            hits.append((m.start(), -len(label_norm), label))
    hits.sort()
    return hits


def extract_pubmed_label(
    text: str,
    strategy: str = "last_label",
    label_style: str = "llaga",
) -> Optional[str]:
    s = normalize_label_text(text)
    if not s:
        return None

    labels = PUBMED_LABEL_STYLES.get(label_style, PUBMED_LABEL_STYLES["llaga"])

    hits: List[Tuple[int, str]] = []
    for key, patterns in PUBMED_PATTERNS.items():
        for pat in patterns:
            for m in re.finditer(pat, s):
                hits.append((m.start(), key))

    if not hits:
        return None

    if strategy == "any_match":
        present = {k for _, k in hits}
        if "type1" in present:
            return labels["type1"]
        if "type2" in present:
            return labels["type2"]
        return labels["experimental"]

    hits.sort(key=lambda x: x[0])
    key = hits[0][1] if strategy == "first_label" else hits[-1][1]
    return labels[key]


def extract_arxiv_code(text: Optional[str]) -> Optional[str]:
    if text is None:
        return None
    match = ARXIV_CODE_RE.search(str(text))
    if match is None:
        return None
    return match.group(0)


def is_arxiv_label_set(labels: Iterable[str]) -> bool:
    labels = list(labels)
    return bool(labels) and all(extract_arxiv_code(label) is not None for label in labels)


def arxiv_code_to_label(labels: Iterable[str]) -> Dict[str, str]:
    code_to_label: Dict[str, str] = {}
    for label in labels:
        code = extract_arxiv_code(label)
        if code is not None and code not in code_to_label:
            code_to_label[code] = label
    return code_to_label


def extract_arxiv_labels(text: str, labels: List[str], topk: Optional[int] = None) -> List[str]:
    code_to_label = arxiv_code_to_label(labels)
    if not code_to_label:
        return []

    raw_text = str(text)
    # Official GraphGPT does set(...) then sorts by first occurrence.
    matches = list(set(re.findall(ARXIV_CODE_RE, raw_text)))
    matches = sorted(matches, key=lambda code: raw_text.index(code))
    out = [code_to_label[code] for code in matches if code in code_to_label]
    if topk is not None:
        return out[:topk]
    return out


def extract_arxiv_label(text: str, labels: List[str], strategy: str = "last_label") -> Optional[str]:
    hits = extract_arxiv_labels(text, labels)
    if not hits:
        return None
    if strategy == "last_label":
        return hits[-1]
    return hits[0]


def extract_generic_label(text: str, labels: List[str], strategy: str = "last_label") -> Optional[str]:
    hits = ordered_generic_hits(text, labels)
    if not hits:
        return None
    if strategy == "any_match":
        return hits[0][2]
    return hits[0][2] if strategy == "first_label" else hits[-1][2]


def extract_label(text: str, labels: List[str], strategy: str = "last_label") -> Optional[str]:
    norm_labels = {normalize_label_text(lb) for lb in labels}
    pubmed_llaga_norms = {
        normalize_label_text(v) for v in PUBMED_LABEL_STYLES["llaga"].values()
    }
    pubmed_graphgpt_norms = {
        normalize_label_text(v) for v in PUBMED_LABEL_STYLES["graphgpt"].values()
    }
    if norm_labels == pubmed_llaga_norms:
        return extract_pubmed_label(text, strategy=strategy, label_style="llaga")
    if norm_labels == pubmed_graphgpt_norms:
        return extract_pubmed_label(text, strategy=strategy, label_style="graphgpt")
    if is_arxiv_label_set(labels):
        return extract_arxiv_label(text, labels, strategy=strategy)
    return extract_generic_label(text, labels, strategy=strategy)


def load_prompt_items(path: Path) -> Dict[str, dict]:
    with path.open("r", encoding="utf-8") as f:
        items = json.load(f)
    out: Dict[str, dict] = {}
    for obj in items:
        sid = obj.get("id")
        qid = parse_question_id(sid)
        if qid is None:
            continue
        conv = obj.get("conversations", [])
        gt = ""
        if isinstance(conv, list) and len(conv) > 1:
            gt = str(conv[1].get("value", "")).strip()
        out[str(sid)] = {"id": sid, "question_id": int(qid), "gt": gt}
    return out


def load_pred_items(pred_dir: Path) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    files = sorted({*pred_dir.glob("*.json"), *pred_dir.glob("*.jsonl")})
    for p in files:
        payload = None
        with p.open("r", encoding="utf-8") as f:
            try:
                payload = json.load(f)
                if isinstance(payload, dict):
                    payload = [payload]
                if not isinstance(payload, list):
                    payload = None
            except json.JSONDecodeError:
                f.seek(0)
                payload = [json.loads(line) for line in f if line.strip()]

        if not payload:
            continue
        for obj in payload:
            sid = obj.get("id")
            qid = obj.get("question_id")
            if qid is None:
                qid = parse_question_id(sid)
            if qid is None:
                continue
            if sid is None:
                sid = str(qid)
            out[str(sid)] = {
                "id": sid,
                "question_id": int(qid),
                "text": str(obj.get("res", obj.get("text", ""))),
                "src_file": p.name,
            }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompting-file", type=Path, required=True)
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--output-hard-ids", type=Path, required=True)
    parser.add_argument("--output-report", type=Path, default=None)
    parser.add_argument(
        "--strategy",
        type=str,
        default="last_label",
        choices=["last_label", "first_label", "any_match"],
        help="How to extract label from generated free-form text.",
    )
    parser.add_argument(
        "--arxiv-topk",
        type=int,
        default=3,
        help="For arxiv labels, match official GraphGPT top-k correctness.",
    )
    parser.add_argument(
        "--require-pred-label",
        action="store_true",
        help="Only evaluate samples where extracted pred label is not None.",
    )
    args = parser.parse_args()

    gt_map = load_prompt_items(args.prompting_file)
    pred_map = load_pred_items(args.pred_dir)

    overlap = sorted(set(gt_map.keys()) & set(pred_map.keys()))
    if not overlap:
        raise ValueError("No overlapping sample ids between prompting-file and pred-dir.")

    labels = sorted(
        {v["gt"] for v in gt_map.values() if str(v.get("gt", "")).strip()},
        key=lambda x: len(str(x)),
        reverse=True,
    )
    if not labels:
        raise ValueError("No GT labels found in prompting-file conversations.")
    arxiv_mode = is_arxiv_label_set(labels)

    hard_ids: List[int] = []
    report_rows: List[dict] = []
    skipped_no_label = 0

    for sid in overlap:
        gt_text = gt_map[sid]["gt"]
        pred_text = pred_map[sid]["text"]
        gt_label = extract_label(gt_text, labels, strategy="any_match") or gt_text
        pred_labels = (
            extract_arxiv_labels(pred_text, labels, topk=max(1, int(args.arxiv_topk)))
            if arxiv_mode
            else []
        )
        pred_label = (
            pred_labels[0]
            if arxiv_mode and pred_labels
            else extract_label(pred_text, labels, strategy=args.strategy)
        )

        if args.require_pred_label and pred_label is None:
            skipped_no_label += 1
            continue

        if arxiv_mode:
            ok = any(
                normalize_label_text(candidate) == normalize_label_text(gt_label)
                for candidate in pred_labels
            )
        else:
            ok = (pred_label is not None) and (
                normalize_label_text(pred_label) == normalize_label_text(gt_label)
            )
        if not ok:
            hard_ids.append(int(gt_map[sid]["question_id"]))

        row = {
            "question_id": int(gt_map[sid]["question_id"]),
            "id": gt_map[sid]["id"],
            "gt_label": gt_label,
            "pred_label": pred_label,
            "correct": bool(ok),
            "pred_text": pred_text,
        }
        if arxiv_mode:
            row["pred_labels_topk"] = pred_labels
            row["arxiv_topk"] = max(1, int(args.arxiv_topk))
        report_rows.append(row)

    hard_ids = sorted(set(hard_ids))
    args.output_hard_ids.parent.mkdir(parents=True, exist_ok=True)
    with args.output_hard_ids.open("w", encoding="utf-8") as f:
        json.dump(hard_ids, f)

    if args.output_report is not None:
        args.output_report.parent.mkdir(parents=True, exist_ok=True)
        with args.output_report.open("w", encoding="utf-8") as f:
            for row in report_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    evaluated = len(report_rows)
    correct = sum(1 for r in report_rows if r["correct"])
    wrong = evaluated - correct

    print("=== GraphGPT Hard ID Extraction ===")
    print(f"prompting_file={args.prompting_file}")
    print(f"pred_dir={args.pred_dir}")
    print(f"labels={labels}")
    if arxiv_mode:
        print(f"arxiv_official_topk={max(1, int(args.arxiv_topk))}")
    print(f"overlap={len(overlap)}")
    print(f"evaluated={evaluated} skipped_no_label={skipped_no_label}")
    print(f"correct={correct} wrong={wrong}")
    print(f"hard_ids={len(hard_ids)} -> {args.output_hard_ids}")
    if args.output_report is not None:
        print(f"report={args.output_report}")


if __name__ == "__main__":
    main()
