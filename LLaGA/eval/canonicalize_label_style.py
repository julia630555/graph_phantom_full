#!/usr/bin/env python3
import argparse
import json

from calc_ccdr_answer_aware import (
    collect_labels,
    extract_pred_label_answer_aware,
    load_records,
)


def main():
    parser = argparse.ArgumentParser(
        description="Canonicalize eval jsonl outputs to pure label style."
    )
    parser.add_argument("--input", required=True, help="Raw eval jsonl")
    parser.add_argument("--output", required=True, help="Canonicalized jsonl")
    parser.add_argument(
        "--unknown-token",
        default="unknown",
        help="Token used when no label can be extracted",
    )
    args = parser.parse_args()

    records, duplicate_count, invalid_count = load_records(args.input)
    labels = collect_labels(records)

    normalized = []
    extracted_count = 0
    unknown_count = 0

    for qid in sorted(records):
        obj = records[qid]
        pred_label, _ = extract_pred_label_answer_aware(obj.get("text", ""), labels)
        if pred_label is None:
            pred_text = args.unknown_token
            unknown_count += 1
        else:
            pred_text = pred_label
            extracted_count += 1

        normalized.append(
            {
                "question_id": int(obj["question_id"]),
                "text": pred_text,
                "gt": obj.get("gt", ""),
            }
        )

    with open(args.output, "w", encoding="utf-8") as f:
        for obj in normalized:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    print(
        f"[done] input={args.input} output={args.output} "
        f"records={len(normalized)} extracted={extracted_count} unknown={unknown_count} "
        f"duplicates={duplicate_count} invalid={invalid_count}"
    )


if __name__ == "__main__":
    main()
