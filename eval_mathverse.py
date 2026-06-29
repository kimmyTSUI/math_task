"""Evaluate MathVerse-style result jsonl files (MC letter + FF numeric)."""

from __future__ import annotations

import argparse
import json
import re
from fractions import Fraction
from pathlib import Path
from typing import Any

SEMANTIC_UNIT_SUFFIX = re.compile(
    r"\s*(?:/|per)?\s*"
    r"(?:year|month|day|hour|hours|hr|hrs|mph|miles|mile|minutes|minute|min|"
    r"lbs|pound|pounds|g|grams|gram|liters|liter|cm|mm|ft|feet|"
    r"cups|cup|seconds|second|sec|bolts|bolt|dozens|dozen)\b",
    re.IGNORECASE,
)


def extract_mc_letter(text: str) -> str:
    value = str(text or "").strip().upper()
    if len(value) == 1 and value in "ABCD":
        return value
    match = re.search(r"\b([ABCD])\b", value)
    return match.group(1) if match else value[:1]


def normalize_numeric_text(text: str) -> str:
    cleaned = (
        str(text or "")
        .replace("$", "")
        .replace("\\mathrm", "")
        .replace("~", " ")
    )
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", cleaned)
    cleaned = SEMANTIC_UNIT_SUFFIX.sub("", cleaned)
    return cleaned.strip()


def extract_numbers(text: str) -> list[float]:
    """Extract numeric candidates (strict-style: first match wins downstream)."""
    cleaned = normalize_numeric_text(text)
    values: list[float] = []

    for frac in re.findall(r"-?\d+\s*/\s*-?\d+", cleaned):
        try:
            values.append(float(Fraction(frac.replace(" ", ""))))
        except (ValueError, ZeroDivisionError):
            continue

    for number in re.findall(r"-?\d+\.\d+", cleaned):
        try:
            values.append(float(number))
        except ValueError:
            continue

    for number in re.findall(r"-?\d+", cleaned):
        try:
            values.append(float(number))
        except ValueError:
            continue

    return values


def numbers_match_semantic(pred_value: float, gt_value: float) -> bool:
    if gt_value == 0:
        return abs(pred_value) < 1e-3
    if abs(pred_value - round(gt_value)) < 0.51:
        return True
    relative_error = abs(pred_value - gt_value) / abs(gt_value)
    return relative_error < 0.02 or abs(pred_value - gt_value) < 0.05


def is_mc_record(record: dict[str, Any]) -> bool:
    sample_id = str(record.get("sample_id", ""))
    if "_mc_" in sample_id:
        return True
    ground_truth = str(record.get("ground_truth", "")).strip().upper()
    return ground_truth in {"A", "B", "C", "D"}


def is_correct_strict(record: dict[str, Any]) -> bool:
    prediction = str(record.get("model_answer") or "").strip()
    ground_truth = str(record.get("ground_truth") or "").strip()
    if not prediction or not ground_truth:
        return False

    if is_mc_record(record):
        return extract_mc_letter(prediction) == extract_mc_letter(ground_truth)

    pred_numbers = extract_numbers(prediction)
    gt_numbers = extract_numbers(ground_truth)
    if pred_numbers and gt_numbers:
        pred_value = pred_numbers[0]
        gt_value = gt_numbers[-1]
        return numbers_match_semantic(pred_value, gt_value)

    return prediction.lower().replace(" ", "") == ground_truth.lower().replace(" ", "")


def is_correct_semantic(record: dict[str, Any]) -> bool:
    prediction = record.get("model_answer")
    ground_truth = str(record.get("ground_truth") or "").strip()
    if prediction is None or not str(prediction).strip() or not ground_truth:
        return False

    pred_text = str(prediction).strip()
    if is_mc_record(record):
        return extract_mc_letter(pred_text) == extract_mc_letter(ground_truth)

    pred_norm = normalize_numeric_text(pred_text).lower()
    gt_norm = normalize_numeric_text(ground_truth).lower()
    if pred_norm and gt_norm and pred_norm == gt_norm:
        return True

    pred_numbers = extract_numbers(pred_text)
    gt_numbers = extract_numbers(ground_truth)
    if pred_numbers and gt_numbers:
        gt_value = gt_numbers[-1]
        return any(numbers_match_semantic(value, gt_value) for value in pred_numbers)

    return pred_text.lower().replace(" ", "") == ground_truth.lower().replace(" ", "")


# Default evaluation mode for Single and MAS: semantic (ignore $, commas, units).
is_correct = is_correct_semantic


def load_records(path: Path, *, dedup: bool = False) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if not dedup:
        return records

    deduped: dict[str, dict[str, Any]] = {}
    for record in records:
        deduped[str(record.get("sample_id", ""))] = record
    return list(deduped.values())


def summarize(
    records: list[dict[str, Any]],
    *,
    semantic: bool = True,
) -> dict[str, Any]:
    judge = is_correct_semantic if semantic else is_correct_strict
    mc_records = [record for record in records if is_mc_record(record)]
    ff_records = [record for record in records if not is_mc_record(record)]

    def count_correct(items: list[dict[str, Any]]) -> int:
        return sum(1 for item in items if judge(item))

    total_correct = count_correct(records)
    mc_correct = count_correct(mc_records)
    ff_correct = count_correct(ff_records)
    errors = sum(1 for record in records if record.get("error"))

    def rate(correct: int, total: int) -> float | None:
        return (100.0 * correct / total) if total else None

    return {
        "total": len(records),
        "correct": total_correct,
        "accuracy": rate(total_correct, len(records)),
        "mc_total": len(mc_records),
        "mc_correct": mc_correct,
        "mc_accuracy": rate(mc_correct, len(mc_records)),
        "ff_total": len(ff_records),
        "ff_correct": ff_correct,
        "ff_accuracy": rate(ff_correct, len(ff_records)),
        "errors": errors,
        "mode": "semantic" if semantic else "strict",
    }


def print_summary(label: str, path: Path, summary: dict[str, Any]) -> None:
    mode = summary.get("mode", "semantic")
    print(f"\n=== {label} ({mode}) ===")
    print(f"path: {path}")
    print(
        f"overall: {summary['correct']}/{summary['total']} "
        f"= {summary['accuracy']:.1f}%"
    )
    if summary.get("errors"):
        print(f"  run errors: {summary['errors']}")
    if summary["mc_total"]:
        print(
            f"  MC: {summary['mc_correct']}/{summary['mc_total']} "
            f"= {summary['mc_accuracy']:.1f}%"
        )
    if summary["ff_total"]:
        print(
            f"  FF: {summary['ff_correct']}/{summary['ff_total']} "
            f"= {summary['ff_accuracy']:.1f}%"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate result jsonl (default: semantic numeric match)",
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="Result jsonl paths (singleResult.jsonl or masResult.jsonl)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Use strict string/first-number matching instead of semantic",
    )
    parser.add_argument(
        "--dedup",
        action="store_true",
        help="Keep last record per sample_id before scoring",
    )
    parser.add_argument(
        "--show-errors",
        action="store_true",
        help="Print incorrect samples",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    semantic = not args.strict
    judge = is_correct_semantic if semantic else is_correct_strict

    for raw_path in args.paths:
        path = Path(raw_path)
        records = load_records(path, dedup=args.dedup)
        summary = summarize(records, semantic=semantic)
        print_summary(path.name, path, summary)

        if args.show_errors:
            print("incorrect:")
            for record in sorted(records, key=lambda item: str(item.get("sample_id", ""))):
                if judge(record):
                    continue
                error = record.get("error")
                suffix = f" error={error!r}" if error else ""
                print(
                    f"  {record.get('sample_id')}: "
                    f"pred={record.get('model_answer')!r} "
                    f"gt={record.get('ground_truth')!r}{suffix}"
                )


if __name__ == "__main__":
    main()
