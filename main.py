"""Entry point for Single-Agent and MAS-Debate 20 Questions runs."""

from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

import config
from agents.llm_client import LLMClient
from agents.mas_debate import MASDebate, MASAgent
from agents.singleAgent import SingleAgent
from tqdm import tqdm
from utils.sample_selection import filter_samples, select_samples

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_jsonl_records(text: str) -> list[dict]:
    records: list[dict] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            item = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise json.JSONDecodeError(
                f"Invalid JSON on line {line_no} of jsonl input",
                exc.doc,
                exc.pos,
            ) from exc
        if not isinstance(item, dict):
            raise ValueError(f"Expected jsonl object on line {line_no}, got {type(item).__name__}")
        records.append(item)
    return records


def _read_dataset_raw(path: Path) -> list | dict:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []

    if path.suffix.lower() == ".jsonl":
        return _load_jsonl_records(text)

    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        if exc.msg != "Extra data":
            raise
        return _load_jsonl_records(text)


def _convert_mathverse_items(path: Path, data: list[dict]) -> list[dict]:
    """Convert MathVerse-style records into geotry sample schema."""
    converted: list[dict] = []
    for idx, item in enumerate(data, start=1):
        sample_index = str(item.get("sample_index") or idx).strip()
        meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
        # Map MathVerse 'testmini' split into our 'test' split by default.
        split = str(meta.get("split") or "test").strip()
        if split == "testmini":
            split = "test"
        image_rel = str(item.get("image") or "").strip()
        image_path = ""
        if image_rel:
            # Keep path relative to repo root for LLMClient image loader.
            image_path = str((path.parent / image_rel).as_posix())
        question = str(item.get("question") or "").strip()
        query_wo = str(item.get("query_wo") or "").strip()
        # Prefer query_wo if present (it instructs to answer with option letter).
        problem = query_wo or question
        qtype = str(item.get("question_type") or "").strip()
        variant = "mc" if qtype == "multi-choice" else "ff"
        converted.append(
            {
                # IMPORTANT: prefix with `geometry_` so we reuse the existing geometry prompts and MAS flow
                # as-is (no dataset-specific prompts). This keeps the experiment comparable.
                "id": f"geometry_mathverse_{variant}_{split}_{int(sample_index):04d}",
                "split": split,
                # Mark as geometry so default `--category geometry` selection still works.
                "category": "geometry",
                "problem": problem,
                "hidden_entity": str(item.get("answer") or "").strip(),
                "image_path": image_path,
                "mathverse": {
                    "sample_index": sample_index,
                    "problem_index": str(item.get("problem_index") or "").strip(),
                    "problem_version": str(item.get("problem_version") or "").strip(),
                    "question_type": str(item.get("question_type") or "").strip(),
                    "question": question,
                    "query_wo": query_wo,
                    "query_cot": str(item.get("query_cot") or "").strip(),
                    "metadata": meta,
                    "raw_image": image_rel,
                },
            }
        )
    return converted


def load_entities_file(path: Path) -> list[dict]:
    data = _read_dataset_raw(path)
    if isinstance(data, list):
        # MathVerse-style JSON: list of problems with question/answer/image.
        # Convert into this project's expected sample schema.
        if data and isinstance(data[0], dict) and "question" in data[0] and "answer" in data[0]:
            return _convert_mathverse_items(path, data)
        return data
    return data.get("samples", [])


def load_entities(path: Path | None = None) -> list[dict]:
    if path is not None:
        return load_entities_file(path)

    samples: list[dict] = []
    for dataset_path in config.DATASET_PATHS:
        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found: {dataset_path}")
        samples.extend(load_entities_file(dataset_path))
    return samples


def get_entities_paths_for_run(args: argparse.Namespace) -> list[str]:
    if args.entities:
        return [str(Path(args.entities))]
    return [str(path) for path in config.DATASET_PATHS]


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


_JSONL_LOCK = threading.Lock()


def append_jsonl_threadsafe(path: Path, record: dict) -> None:
    with _JSONL_LOCK:
        append_jsonl(path, record)


def _resolve_output_paths(
    args: argparse.Namespace,
    *,
    default_path: Path,
    result_filename: str,
) -> tuple[Path, Path]:
    if args.results_dir:
        results_dir = Path(args.results_dir)
        output_path = results_dir / result_filename
        run_config_path = results_dir / "run_config.json"
    elif args.output:
        output_path = Path(args.output)
        run_config_path = config.RUN_CONFIG_PATH
    else:
        output_path = default_path
        run_config_path = config.RUN_CONFIG_PATH
    return output_path, run_config_path


def _run_samples(
    samples: list[dict],
    *,
    workers: int,
    method: str,
    output_path: Path,
    progress_desc: str,
    process_sample: Callable[[dict], dict],
) -> int:
    """Run samples sequentially or in parallel; returns samples_completed."""
    progress = tqdm(
        total=len(samples),
        desc=progress_desc,
        unit="sample",
        dynamic_ncols=True,
    )
    samples_completed = 0

    def _handle_result(sample: dict, result: dict) -> None:
        nonlocal samples_completed
        hidden_entity = sample["hidden_entity"]
        sample_id = sample["id"]
        append_jsonl_threadsafe(output_path, result)
        samples_completed += 1
        progress.set_description(f"{progress_desc} [{sample_id}]")
        progress.set_postfix(
            gt=hidden_entity[:16],
            ans=(result.get("model_answer") or "—")[:16],
            err=bool(result.get("error")),
            refresh=True,
        )
        progress.update(1)

    if workers <= 1:
        for sample in samples:
            try:
                result = process_sample(sample)
            except Exception as exc:  # noqa: BLE001 - keep batch running on per-sample failure
                result = build_error_result(
                    sample_id=sample["id"],
                    hidden_entity=sample["hidden_entity"],
                    method=method,
                    exc=exc,
                    problem=sample.get("problem") or sample.get("question") or "",
                    image_path=sample.get("image_path") or "",
                )
                tqdm.write(
                    f"[{progress_desc}] {sample['id']} failed: {type(exc).__name__}: {exc}"
                )
            _handle_result(sample, result)
        return samples_completed

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(process_sample, sample): sample for sample in samples}
        for future in as_completed(futures):
            sample = futures[future]
            try:
                result = future.result()
            except Exception as exc:  # noqa: BLE001 - keep batch running on per-sample failure
                result = build_error_result(
                    sample_id=sample["id"],
                    hidden_entity=sample["hidden_entity"],
                    method=method,
                    exc=exc,
                    problem=sample.get("problem") or sample.get("question") or "",
                    image_path=sample.get("image_path") or "",
                )
                tqdm.write(
                    f"[{progress_desc}] {sample['id']} failed: {type(exc).__name__}: {exc}"
                )
            _handle_result(sample, result)

    return samples_completed


def write_run_config(path: Path, run_config: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(run_config, f, ensure_ascii=False, indent=2)
        f.write("\n")


def finalize_run_config(
    path: Path,
    run_config: dict,
    *,
    token_clients: list[tuple[str, LLMClient]],
    samples_completed: int,
) -> None:
    """Write final run_config including aggregated token usage."""
    run_config["token_usage"] = config.summarize_token_usage(token_clients)
    run_config["samples_completed"] = samples_completed
    write_run_config(path, run_config)


def build_error_result(
    *,
    sample_id: str,
    hidden_entity: str,
    method: str,
    exc: Exception,
    problem: str = "",
    image_path: str = "",
) -> dict:
    """Build a jsonl record when a single sample fails."""
    return {
        "sample_id": sample_id,
        "method": method,
        "problem": problem,
        "image_path": image_path,
        "ground_truth": hidden_entity,
        "model_answer": None,
        "model_probability": None,
        "solve_log": {},
        "error": {
            "type": type(exc).__name__,
            "message": str(exc),
        },
    }


_SINGLE_THREAD_LOCAL = threading.local()
_SINGLE_CLIENTS_LOCK = threading.Lock()
_SINGLE_WORKER_CLIENTS: dict[int, LLMClient] = {}


def _get_thread_single_agent(*, mock: bool) -> SingleAgent:
    if not hasattr(_SINGLE_THREAD_LOCAL, "agent"):
        client = LLMClient(
            mock=mock,
            model=config.LLM_MODEL,
            temperature=config.LLM_TEMPERATURE,
        )
        _SINGLE_THREAD_LOCAL.client = client
        _SINGLE_THREAD_LOCAL.agent = SingleAgent(llm_client=client)
        with _SINGLE_CLIENTS_LOCK:
            _SINGLE_WORKER_CLIENTS[threading.get_ident()] = client
    return _SINGLE_THREAD_LOCAL.agent


def _collect_single_token_clients() -> list[tuple[str, LLMClient]]:
    with _SINGLE_CLIENTS_LOCK:
        clients = list(_SINGLE_WORKER_CLIENTS.values())
    if not clients:
        return []
    if len(clients) == 1:
        return [("player", clients[0])]
    return [(f"player_worker_{idx}", client) for idx, client in enumerate(clients)]


_MAS_THREAD_LOCAL = threading.local()
_MAS_CLIENTS_LOCK = threading.Lock()
_MAS_WORKER_AGENTS: dict[int, tuple[list[MASAgent], LLMClient]] = {}


def _get_thread_mas_debate(*, mock: bool) -> MASDebate:
    if not hasattr(_MAS_THREAD_LOCAL, "agent"):
        mas_agents = [
            MASAgent(
                name=name,
                llm_client=LLMClient(
                    mock=mock,
                    model=config.LLM_MODEL,
                    temperature=config.LLM_TEMPERATURE,
                ),
            )
            for name in config.MAS_AGENT_NAMES[: config.NUM_MAS_AGENTS]
        ]
        debate_client = LLMClient(
            mock=mock,
            model=config.LLM_MODEL,
            temperature=config.LLM_TEMPERATURE,
        )
        _MAS_THREAD_LOCAL.agent = MASDebate(
            agents=mas_agents,
            debate_llm_client=debate_client,
        )
        with _MAS_CLIENTS_LOCK:
            _MAS_WORKER_AGENTS[threading.get_ident()] = (mas_agents, debate_client)
    return _MAS_THREAD_LOCAL.agent


def _collect_mas_token_clients() -> list[tuple[str, LLMClient]]:
    with _MAS_CLIENTS_LOCK:
        groups = list(_MAS_WORKER_AGENTS.items())
    token_clients: list[tuple[str, LLMClient]] = []
    for worker_idx, (_, (mas_agents, debate_client)) in enumerate(groups):
        prefix = f"worker_{worker_idx}"
        for agent in mas_agents:
            token_clients.append((f"{prefix}_mas_{agent.name}", agent.llm_client))
        token_clients.append((f"{prefix}_debate", debate_client))
    return token_clients


def run_single(args: argparse.Namespace) -> None:
    entities_path = Path(args.entities) if args.entities else None
    all_samples = load_entities(entities_path)
    pool = filter_samples(all_samples, split=args.split, category=args.category)
    samples = select_samples(
        all_samples,
        split=args.split,
        category=args.category,
        offset=args.offset,
        limit=args.limit,
        shuffle=args.shuffle,
        seed=args.seed,
    )

    if not pool:
        raise SystemExit(
            f"No samples in pool for split={args.split!r}, category={args.category!r}"
        )
    if not samples:
        raise SystemExit("No samples selected (check --limit / --offset).")

    workers = max(1, args.workers)
    global _SINGLE_WORKER_CLIENTS
    _SINGLE_WORKER_CLIENTS = {}

    output_path, run_config_path = _resolve_output_paths(
        args,
        default_path=config.SINGLE_RESULT_PATH,
        result_filename="singleResult.jsonl",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_config_path.parent.mkdir(parents=True, exist_ok=True)

    if args.overwrite and output_path.exists():
        output_path.unlink()

    run_config = config.get_run_config(
        method=config.METHOD_SINGLE_AGENT,
        mock=args.mock,
        entities_paths=get_entities_paths_for_run(args),
        output_path=str(output_path),
        split=args.split,
        category=args.category,
        shuffle=args.shuffle,
        seed=args.seed,
        pool_size=len(pool),
        limit=args.limit,
        offset=args.offset,
        single_config={
            "max_reflection_rounds": config.MAX_DEBATE_ROUNDS,
            "self_reflection": True,
            "workers": workers,
        },
        token_usage=config.empty_token_usage_summary(),
    )
    write_run_config(run_config_path, run_config)

    def process_sample(sample: dict) -> dict:
        agent = _get_thread_single_agent(mock=args.mock)
        return agent.play(
            sample_id=sample["id"],
            hidden_entity=sample["hidden_entity"],
            problem=sample.get("problem") or sample.get("question") or "",
            image_path=sample.get("image_path") or "",
        )

    samples_completed = _run_samples(
        samples,
        workers=workers,
        method=config.METHOD_SINGLE_AGENT,
        output_path=output_path,
        progress_desc="SingleAgent",
        process_sample=process_sample,
    )

    finalize_run_config(
        run_config_path,
        run_config,
        token_clients=_collect_single_token_clients(),
        samples_completed=samples_completed,
    )


def run_mas(args: argparse.Namespace) -> None:
    entities_path = Path(args.entities) if args.entities else None
    all_samples = load_entities(entities_path)
    pool = filter_samples(all_samples, split=args.split, category=args.category)
    samples = select_samples(
        all_samples,
        split=args.split,
        category=args.category,
        offset=args.offset,
        limit=args.limit,
        shuffle=args.shuffle,
        seed=args.seed,
    )

    if not pool:
        raise SystemExit(
            f"No samples in pool for split={args.split!r}, category={args.category!r}"
        )
    if not samples:
        raise SystemExit("No samples selected (check --limit / --offset).")

    workers = max(1, args.workers)
    global _MAS_WORKER_AGENTS
    _MAS_WORKER_AGENTS = {}

    output_path, run_config_path = _resolve_output_paths(
        args,
        default_path=config.MAS_RESULT_PATH,
        result_filename="masResult.jsonl",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_config_path.parent.mkdir(parents=True, exist_ok=True)

    if args.overwrite and output_path.exists():
        output_path.unlink()

    run_config = config.get_run_config(
        method=config.METHOD_MAS_DEBATE,
        mock=args.mock,
        entities_paths=get_entities_paths_for_run(args),
        output_path=str(output_path),
        split=args.split,
        category=args.category,
        shuffle=args.shuffle,
        seed=args.seed,
        pool_size=len(pool),
        limit=args.limit,
        offset=args.offset,
        mas_config={
            "num_agents": config.NUM_MAS_AGENTS,
            "agent_names": list(config.MAS_AGENT_NAMES[: config.NUM_MAS_AGENTS]),
            "max_debate_rounds": config.MAX_DEBATE_ROUNDS,
            "debate_mode": config.MAS_DEBATE_MODE,
            "workers": workers,
        },
        token_usage=config.empty_token_usage_summary(),
    )
    write_run_config(run_config_path, run_config)

    def process_sample(sample: dict) -> dict:
        agent = _get_thread_mas_debate(mock=args.mock)
        return agent.play(
            sample_id=sample["id"],
            hidden_entity=sample["hidden_entity"],
            problem=sample.get("problem") or sample.get("question") or "",
            image_path=sample.get("image_path") or "",
        )

    samples_completed = _run_samples(
        samples,
        workers=workers,
        method=config.METHOD_MAS_DEBATE,
        output_path=output_path,
        progress_desc="MASDebate",
        process_sample=process_sample,
    )

    finalize_run_config(
        run_config_path,
        run_config,
        token_clients=_collect_mas_token_clients(),
        samples_completed=samples_completed,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="math_task: Single self-reflection & MAS structured debate")
    parser.add_argument(
        "--mode",
        choices=["single", "mas"],
        default="single",
        help="Run mode (single or mas debate)",
    )
    parser.add_argument("--limit", type=int, default=None, help="Max samples to run")
    parser.add_argument("--offset", type=int, default=0, help="Skip first N after shuffle")
    parser.add_argument(
        "--split",
        choices=["all", "dev", "test", "train"],
        default="all",
        help="Filter entities by split (default: all)",
    )
    parser.add_argument(
        "--category",
        choices=["all", "geometry", "things", "person", "celebs"],
        default="geometry",
        help="Filter entities by category (default: geometry)",
    )
    parser.add_argument(
        "--shuffle",
        action="store_true",
        help="Randomly shuffle pool before offset/limit (random draw from things+person)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed when --shuffle is set (reproducible random samples)",
    )
    parser.add_argument(
        "--entities",
        type=str,
        default=None,
        help="Path to dataset json/jsonl (default: data/mathverse_data/testmini_text_only_mixed200.json)",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=None,
        help="Directory for singleResult.jsonl and run_config.json",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output jsonl path (default: results/singleResult.jsonl)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output file instead of appending",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use mock LLM responses (no API key required)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of samples to process in parallel (default: 1)",
    )
    parser.add_argument(
        "--debate-mode",
        choices=["structured"],
        default="structured",
        help="MAS debate style (math_task only supports structured)",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.debate_mode is not None:
        config.MAS_DEBATE_MODE = args.debate_mode

    if args.mode == "single":
        run_single(args)
        return
    if args.mode == "mas":
        run_mas(args)
        return

    raise SystemExit(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    main()
