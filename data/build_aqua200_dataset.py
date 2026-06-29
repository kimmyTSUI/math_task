"""Build AQuA200.jsonl from agieval-math (100 fill-in) and AQuA-RAT (100 MC)."""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DEFAULT_OUTPUT = DATA_DIR / "AQuA200.jsonl"
DEFAULT_SEED = 42

AGIEVAL_COUNT = 100
AQUA_COUNT = 100

AGIEVAL_QUERY_RE = re.compile(r"^Q:\s*(.*?)\nA:\s*The answer is\s*$", re.DOTALL)
AQUA_OPTION_RE = re.compile(r"^([A-E])\)\s*(.*)$")


def parse_agieval_query(query: str) -> str:
    text = str(query or "").strip()
    match = AGIEVAL_QUERY_RE.match(text)
    if match:
        return match.group(1).strip()
    if text.startswith("Q:"):
        text = text[2:].strip()
    if "\nA:" in text:
        text = text.split("\nA:", maxsplit=1)[0].strip()
    return text


def format_aqua_options(options: list[str]) -> tuple[str, dict[str, str]]:
    lines: list[str] = []
    option_map: dict[str, str] = {}
    for raw in options:
        text = str(raw or "").strip()
        match = AQUA_OPTION_RE.match(text)
        if match:
            letter, value = match.group(1), match.group(2).strip()
        else:
            letter = text[:1].upper()
            value = text[1:].lstrip(") ").strip()
        lines.append(f"{letter}:{value}")
        option_map[letter] = value
    return "Choices:\n" + "\n".join(lines), option_map


def build_agieval_samples(rows: list[dict], *, rng: random.Random) -> list[dict]:
    picked = rng.sample(rows, AGIEVAL_COUNT)
    samples: list[dict] = []
    for index, row in enumerate(picked, start=1):
        question = parse_agieval_query(str(row.get("query") or ""))
        answer = str(row.get("answer") or "").strip()
        query_wo = (
            "Please directly answer the question and provide the final value, "
            "e.g., 1, 2.5, 300.\n"
            f"Question: {question}"
        )
        query_cot = (
            "Please first conduct reasoning, and then answer the question and provide "
            "the final value, e.g., 1, 2.5, 300, at the end.\n"
            f"Question: {question}"
        )
        samples.append(
            {
                "sample_index": str(index),
                "problem_index": str(index),
                "problem_version": "Text Only",
                "question": question,
                "image": "",
                "answer": answer,
                "question_type": "free-form",
                "metadata": {
                    "split": "test",
                    "source": "agieval-math",
                    "subject": "Math",
                    "subfield": "Fill-in-the-blank",
                },
                "query_wo": query_wo,
                "query_cot": query_cot,
            }
        )
    return samples


def build_aqua_samples(rows: list[dict], *, rng: random.Random) -> list[dict]:
    picked = rng.sample(rows, AQUA_COUNT)
    samples: list[dict] = []
    for index, row in enumerate(picked, start=1):
        question_text = str(row.get("question") or "").strip()
        options = row.get("options") or []
        choices_block, _ = format_aqua_options(list(options))
        question = f"{question_text}\n{choices_block}"
        answer = str(row.get("correct") or "").strip().upper()
        query_wo = (
            "Please directly answer the question and provide the correct option letter, "
            "e.g., A, B, C, D.\n"
            f"Question: {question}"
        )
        query_cot = (
            "Please first conduct reasoning, and then answer the question and provide "
            "the correct option letter, e.g., A, B, C, D, at the end.\n"
            f"Question: {question}"
        )
        samples.append(
            {
                "sample_index": str(AGIEVAL_COUNT + index),
                "problem_index": str(AGIEVAL_COUNT + index),
                "problem_version": "Text Only",
                "question": question,
                "image": "",
                "answer": answer,
                "question_type": "multi-choice",
                "metadata": {
                    "split": "test",
                    "source": "AQuA-RAT",
                    "subject": "Math",
                    "subfield": "Arithmetic Reasoning",
                },
                "query_wo": query_wo,
                "query_cot": query_cot,
                "aqua": {
                    "options": list(options),
                    "rationale": str(row.get("rationale") or "").strip(),
                },
            }
        )
    return samples


def load_source_rows() -> tuple[list[dict], list[dict]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Missing dependency: pip install datasets") from exc

    agieval = load_dataset("hails/agieval-math")
    aqua = load_dataset("deepmind/aqua_rat")
    agieval_rows = list(agieval["test"])
    aqua_rows = list(aqua["test"])
    if len(agieval_rows) < AGIEVAL_COUNT:
        raise SystemExit(
            f"Need at least {AGIEVAL_COUNT} agieval-math samples, got {len(agieval_rows)}"
        )
    if len(aqua_rows) < AQUA_COUNT:
        raise SystemExit(
            f"Need at least {AQUA_COUNT} AQuA-RAT test samples, got {len(aqua_rows)}"
        )
    return agieval_rows, aqua_rows


def write_jsonl(path: Path, samples: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample, ensure_ascii=False) + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build AQuA200.jsonl")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output jsonl path (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed for sampling (default: {DEFAULT_SEED})",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    rng = random.Random(args.seed)
    agieval_rows, aqua_rows = load_source_rows()

    agieval_samples = build_agieval_samples(agieval_rows, rng=rng)
    aqua_samples = build_aqua_samples(aqua_rows, rng=rng)
    samples = agieval_samples + aqua_samples

    write_jsonl(args.output, samples)

    ff_count = sum(1 for s in samples if s["question_type"] == "free-form")
    mc_count = sum(1 for s in samples if s["question_type"] == "multi-choice")
    print(f"Wrote {len(samples)} samples to {args.output}")
    print(f"  free-form (agieval-math): {ff_count}")
    print(f"  multi-choice (AQuA-RAT): {mc_count}")
    print(f"  seed={args.seed}")


if __name__ == "__main__":
    main()
