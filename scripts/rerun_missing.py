#!/usr/bin/env python3
"""Re-run samples that are missing from a result jsonl (one sample per invocation)."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import main as geotry_main
from eval_mathverse import load_records


def _result_path(results_dir: Path, mode: str) -> Path:
    name = "masResult.jsonl" if mode == "mas" else "singleResult.jsonl"
    return results_dir / name


def _missing_sample_ids(
    *,
    entities_path: Path,
    results_dir: Path,
    mode: str,
) -> list[tuple[str, int]]:
    """Return (sample_id, offset) for samples not yet in the result file."""
    all_samples = geotry_main.load_entities_file(entities_path)
    result_path = _result_path(results_dir, mode)

    done_ids: set[str] = set()
    if result_path.exists():
        done_ids = {str(r["sample_id"]) for r in load_records(result_path, dedup=True)}

    missing: list[tuple[str, int]] = []
    for offset, sample in enumerate(all_samples):
        sample_id = str(sample["id"])
        if sample_id not in done_ids:
            missing.append((sample_id, offset))
    return missing


def _run_one(
    *,
    mode: str,
    entities_path: Path,
    results_dir: Path,
    offset: int,
    mock: bool,
) -> int:
    cmd = [
        sys.executable,
        str(ROOT / "main.py"),
        "--mode",
        mode,
        "--entities",
        str(entities_path),
        "--offset",
        str(offset),
        "--limit",
        "1",
        "--workers",
        "1",
        "--results-dir",
        str(results_dir),
    ]
    if mock:
        cmd.append("--mock")
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    return subprocess.call(cmd)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Re-run missing samples one by one (append to existing jsonl).",
    )
    parser.add_argument(
        "--mode",
        choices=["single", "mas"],
        default="mas",
        help="Run mode (default: mas)",
    )
    parser.add_argument(
        "--entities",
        type=Path,
        default=ROOT / "data/mathverse_data/testmini_text_only_mixed200.json",
        help="Dataset json path",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        required=True,
        help="Directory containing masResult.jsonl or singleResult.jsonl",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Pass --mock to main.py",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only list missing samples; do not call main.py",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    results_dir = args.results_dir.resolve()
    entities_path = args.entities.resolve()

    if not entities_path.exists():
        raise SystemExit(f"Dataset not found: {entities_path}")

    missing = _missing_sample_ids(
        entities_path=entities_path,
        results_dir=results_dir,
        mode=args.mode,
    )
    result_path = _result_path(results_dir, args.mode)

    print(f"results: {result_path}")
    print(f"missing: {len(missing)} / {len(geotry_main.load_entities_file(entities_path))}")

    if not missing:
        print("Nothing to re-run.")
        return

    for sample_id, offset in missing:
        print(f"  - {sample_id} (offset={offset})")

    if args.dry_run:
        return

    failed: list[str] = []
    for sample_id, offset in missing:
        print(f"\n=== {sample_id} ({offset + 1}) ===", flush=True)
        code = _run_one(
            mode=args.mode,
            entities_path=entities_path,
            results_dir=results_dir,
            offset=offset,
            mock=args.mock,
        )
        if code != 0:
            failed.append(sample_id)
            print(f"FAILED exit={code}: {sample_id}", flush=True)

    if failed:
        raise SystemExit(f"Failed samples ({len(failed)}): {', '.join(failed)}")


if __name__ == "__main__":
    main()
