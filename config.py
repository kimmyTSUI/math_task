"""Configuration for math_task — Single self-reflection + MAS structured debate."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

try:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
except ImportError:
    pass

DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

DEFAULT_DATASET = DATA_DIR / "mathverse_data" / "testmini_text_only_mixed200.json"
DATASET_PATHS = [DEFAULT_DATASET]
ENTITIES_PATH = DEFAULT_DATASET

SINGLE_RESULT_PATH = RESULTS_DIR / "singleResult.jsonl"
MAS_RESULT_PATH = RESULTS_DIR / "masResult.jsonl"
RUN_CONFIG_PATH = RESULTS_DIR / "run_config.json"

MAX_TURNS = 40
FULL_SCORE_TURN_LIMIT = 20
GUESS_CONFIDENCE_THRESHOLD = 0.5

NUM_MAS_AGENTS = 3
MAS_AGENT_NAMES = ["A", "B", "C"]
MAX_DEBATE_ROUNDS = 5
DEBATE_PHASES = ("POSITION", "RESPONSE", "VOTE")
DEBATE_TYPE_QUESTION = "QUESTION_DEBATE"
DEBATE_TYPE_GUESS = "GUESS_DEBATE"

# Math tasks: agents solve and debate their own answers (no 20-questions game).
MAS_GUESS_ONLY = True
# Only structured debate is supported in this project (challenge / discussion / silent_update).
MAS_DEBATE_MODE = os.getenv("MAS_DEBATE_MODE", "structured").strip().lower()
if MAS_DEBATE_MODE != "structured":
    raise ValueError(
        f"math_task only supports MAS_DEBATE_MODE=structured, got {MAS_DEBATE_MODE!r}"
    )

LLM_MODEL = os.getenv("LLM_MODEL", "qwen/qwen3.7-plus")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.7"))

LLM_API_KEY = (
    os.getenv("DEEPSEEK_API_KEY")
    or os.getenv("OPENROUTER_API_KEY")
    or os.getenv("OPENAI_API_KEY", "")
)
OPENAI_API_BASE = os.getenv("OPENAI_API_BASE", "https://openrouter.ai/api/v1")
LLM_THINKING_MODE = os.getenv("LLM_THINKING_MODE", "auto").strip().lower()
OPENROUTER_HTTP_REFERER = os.getenv("OPENROUTER_HTTP_REFERER", "")
OPENROUTER_APP_TITLE = os.getenv("OPENROUTER_APP_TITLE", "math_task")
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "3"))
LLM_RETRY_DELAY_SEC = float(os.getenv("LLM_RETRY_DELAY_SEC", "2.0"))
LLM_REQUEST_TIMEOUT_SEC = float(os.getenv("LLM_REQUEST_TIMEOUT_SEC", "120"))

OPENAI_API_KEY = LLM_API_KEY

METHOD_SINGLE_AGENT = "SingleAgent"
METHOD_MAS_DEBATE = "MASDebate"


def normalize_entity_name(name: str) -> str:
    return name.strip().lower()


def normalize_action_content(action_type: str, content: str) -> str:
    action_type = action_type.strip().upper()
    content = content.strip()
    if action_type == "GUESS":
        return normalize_entity_name(content)
    return " ".join(content.lower().split())


def get_model_config() -> dict:
    return {
        "player": {
            "model": LLM_MODEL,
            "temperature": LLM_TEMPERATURE,
        },
        "api_base": OPENAI_API_BASE,
    }


def get_game_config() -> dict:
    return {
        "max_turns": MAX_TURNS,
        "full_score_turns": FULL_SCORE_TURN_LIMIT,
        "guess_threshold": GUESS_CONFIDENCE_THRESHOLD,
    }


def get_run_config(*, method: str, mock: bool = False, **extra: object) -> dict:
    return {
        "method": method,
        "mock": mock,
        "model_config": get_model_config(),
        "game_config": get_game_config(),
        **extra,
    }


class TokenUsageStats:
    __slots__ = ("model", "request_count", "prompt_tokens", "completion_tokens", "total_tokens")

    def __init__(self, *, model: str = "") -> None:
        self.model = model
        self.request_count = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0

    def record(
        self,
        *,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int | None = None,
    ) -> None:
        self.request_count += 1
        prompt_tokens = max(prompt_tokens, 0)
        completion_tokens = max(completion_tokens, 0)
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        if total_tokens is None:
            total_tokens = prompt_tokens + completion_tokens
        self.total_tokens += max(total_tokens, 0)

    def merge(self, other: "TokenUsageStats") -> None:
        self.request_count += other.request_count
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.total_tokens += other.total_tokens

    def to_dict(self) -> dict[str, int | str]:
        return {
            "model": self.model,
            "request_count": self.request_count,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


def empty_token_usage_summary() -> dict:
    return {
        "total": {
            "request_count": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
        "by_role": [],
    }


def summarize_token_usage(clients: list[tuple[str, object]]) -> dict:
    by_role: list[dict[str, int | str]] = []
    total = TokenUsageStats()

    for role, client in clients:
        stats: TokenUsageStats = client.usage_stats
        entry = {"role": role, **stats.to_dict()}
        if not entry.get("model"):
            entry["model"] = getattr(client, "model", "")
        by_role.append(entry)
        total.merge(stats)

    return {
        "total": {
            "request_count": total.request_count,
            "prompt_tokens": total.prompt_tokens,
            "completion_tokens": total.completion_tokens,
            "total_tokens": total.total_tokens,
        },
        "by_role": by_role,
    }
