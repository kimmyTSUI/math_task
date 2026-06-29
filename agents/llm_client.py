"""LLM API client with JSON-oriented chat calls and retries."""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path
from typing import Any

import config


def resolve_image_path(image_path: str | None) -> Path | None:
    if not image_path:
        return None
    path = Path(image_path)
    if not path.is_absolute():
        path = config.PROJECT_ROOT / path
    return path if path.exists() else None


def build_user_message_content(user_prompt: str, image_path: str | None = None) -> str | list[dict[str, Any]]:
    path = resolve_image_path(image_path)
    if path is None:
        return user_prompt

    encoded = base64.standard_b64encode(path.read_bytes()).decode("ascii")
    suffix = path.suffix.lower()
    mime = "image/jpeg" if suffix in {".jpg", ".jpeg"} else "image/png"
    return [
        {"type": "text", "text": user_prompt},
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
    ]


class LLMClient:
    """OpenAI-compatible chat client."""

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float | None = None,
        max_retries: int | None = None,
        retry_delay_sec: float | None = None,
        mock: bool = False,
    ) -> None:
        self.model = model or config.LLM_MODEL
        self.api_key = api_key if api_key is not None else config.LLM_API_KEY
        self.base_url = base_url or config.OPENAI_API_BASE
        self.temperature = config.LLM_TEMPERATURE if temperature is None else temperature
        self.max_retries = config.LLM_MAX_RETRIES if max_retries is None else max_retries
        self.retry_delay_sec = (
            config.LLM_RETRY_DELAY_SEC if retry_delay_sec is None else retry_delay_sec
        )
        self.mock = mock
        self._client = None
        self.usage_stats = config.TokenUsageStats(model=self.model)

    def _get_client(self):
        if self._client is None:
            import httpx
            from openai import OpenAI

            default_headers: dict[str, str] = {}
            if config.OPENROUTER_HTTP_REFERER:
                default_headers["HTTP-Referer"] = config.OPENROUTER_HTTP_REFERER
            if config.OPENROUTER_APP_TITLE:
                default_headers["X-Title"] = config.OPENROUTER_APP_TITLE

            timeout = httpx.Timeout(
                config.LLM_REQUEST_TIMEOUT_SEC,
                connect=30.0,
            )
            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                default_headers=default_headers or None,
                timeout=timeout,
            )
        return self._client

    def chat(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        image_path: str | None = None,
        response_format_json: bool = True,
    ) -> str:
        """Call the chat API and return raw assistant text."""
        if self.mock:
            return self._mock_response(system_prompt=system_prompt, user_prompt=user_prompt)

        if not self.api_key:
            raise RuntimeError(
                "No LLM API key found. Set DEEPSEEK_API_KEY, OPENROUTER_API_KEY, "
                "or OPENAI_API_KEY in .env, or run with --mock for dry-run."
            )

        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": build_user_message_content(user_prompt, image_path),
            },
        ]
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if response_format_json:
            kwargs["response_format"] = {"type": "json_object"}

        extra_body = self._extra_request_body()
        if extra_body:
            kwargs["extra_body"] = extra_body

        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self._get_client().chat.completions.create(**kwargs)
                content = response.choices[0].message.content
                if not content:
                    raise RuntimeError("Empty response from LLM")
                self._record_usage(response)
                return content.strip()
            except Exception as exc:  # noqa: BLE001 - retry on any API failure
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(self.retry_delay_sec * attempt)
        raise RuntimeError(
            f"LLM request failed after {self.max_retries} retries "
            f"(model={self.model}, timeout={config.LLM_REQUEST_TIMEOUT_SEC}s): {last_error}"
        )

    def _extra_request_body(self) -> dict[str, Any]:
        """Provider-specific request fields (e.g. DeepSeek thinking mode)."""
        mode = config.LLM_THINKING_MODE
        if mode == "auto":
            if "deepseek.com" not in self.base_url:
                return {}
            model_name = self.model.split("/")[-1].lower()
            if not model_name.startswith("deepseek-v4"):
                return {}
            mode = "disabled"
        if mode not in {"enabled", "disabled"}:
            return {}
        return {"thinking": {"type": mode}}

    def _record_usage(self, response: Any) -> None:
        usage = getattr(response, "usage", None)
        if usage is None:
            return
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        total_tokens = getattr(usage, "total_tokens", None)
        if total_tokens is not None:
            total_tokens = int(total_tokens or 0)
        self.usage_stats.record(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )

    def _mock_response(self, *, system_prompt: str, user_prompt: str) -> str:
        """Deterministic mock responses for dry-run without API key."""
        self.usage_stats.record(prompt_tokens=0, completion_tokens=0, total_tokens=0)

        if "Phase: POSITION" in user_prompt:
            return self._mock_real_debate_position(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )
        if "Phase: RESPONSE" in user_prompt:
            return self._mock_real_debate_response_phase(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )
        if "Phase: VOTE" in user_prompt:
            return self._mock_real_debate_vote(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )

        if (
            "Agent proposals (independent answers):" in user_prompt
            or (
                "Agent proposals:" in user_prompt
                and "shared debate state" in user_prompt.lower()
            )
        ):
            return self._mock_debate_response(user_prompt=user_prompt)

        if "make your own independent proposal" in user_prompt:
            return self._mock_mas_agent_response(user_prompt=user_prompt)

        if (
            "revise your answer" in user_prompt.lower()
            or "update your answer" in user_prompt.lower()
            or "update your option letter" in user_prompt.lower()
            or "debate round" in user_prompt.lower() and "discussion:" in user_prompt.lower()
        ):
            return self._mock_mas_update_response(user_prompt=user_prompt)

        if "Problem:" in user_prompt and "You are Agent" in user_prompt and "Solve independently" in user_prompt:
            return self._mock_mas_agent_response(user_prompt=user_prompt)

        if "Problem:" in user_prompt and "You are Agent" in user_prompt:
            return self._mock_mas_agent_response(user_prompt=user_prompt)

        if "Problem:" in user_prompt and "Solve this problem independently" in user_prompt:
            return json.dumps(
                {
                    "top1_candidate": {"name": "triangle", "probability": 0.7},
                    "proposal": {"type": "GUESS", "content": "triangle"},
                }
            )

        if (
            "Problem:" in user_prompt
            and "Your current answer:" in user_prompt
            and "set submit to true" in user_prompt
        ):
            return self._mock_single_reflect_response(user_prompt=user_prompt)

        if "Problem:" in user_prompt and "Solve the problem and give your final answer" in user_prompt:
            return json.dumps(
                {
                    "top1_candidate": {"name": "triangle", "probability": 0.7},
                    "proposal": {"type": "GUESS", "content": "triangle"},
                }
            )

        if "Problem:" in user_prompt and "Answer with the correct option letter only" in user_prompt:
            return json.dumps(
                {
                    "top1_candidate": {"name": "A", "probability": 0.8},
                    "proposal": {"type": "GUESS", "content": "A"},
                }
            )

        turn_count = user_prompt.count("Turn ")
        if turn_count >= 2:
            return json.dumps(
                {
                    "top5_candidates": [
                        {"name": "Deer", "probability": 0.55},
                        {"name": "Dog", "probability": 0.15},
                        {"name": "Cat", "probability": 0.1},
                        {"name": "Horse", "probability": 0.1},
                        {"name": "Bird", "probability": 0.1},
                    ],
                    "proposal": {"type": "GUESS", "content": "Deer"},
                }
            )

        return json.dumps(
            {
                "top5_candidates": [
                    {"name": "Deer", "probability": 0.2},
                    {"name": "Dog", "probability": 0.2},
                    {"name": "Cat", "probability": 0.2},
                    {"name": "Horse", "probability": 0.2},
                    {"name": "Bird", "probability": 0.2},
                ],
                "proposal": {
                    "type": "QUESTION",
                    "content": "Is it an animal?",
                },
            }
        )

    def _mock_real_debate_agent_name(self, *, system_prompt: str) -> str:
        if "You are Agent " in system_prompt:
            rest = system_prompt.split("You are Agent ", 1)[1]
            return rest.split()[0].strip()
        return "A"

    def _mock_real_debate_answer(self, agent_name: str) -> str:
        return {"A": "triangle", "B": "triangle", "C": "triangle"}.get(agent_name, "triangle")

    def _mock_real_debate_position(self, *, system_prompt: str, user_prompt: str) -> str:
        agent_name = self._mock_real_debate_agent_name(system_prompt=system_prompt)
        answer = self._mock_real_debate_answer(agent_name)
        return json.dumps(
            {
                "agent": agent_name,
                "utterance_type": "POSITION",
                "position": "GUESS",
                "content": answer,
                "rationale": f"I believe the answer is {answer}.",
                "top1_candidate": {"name": answer, "probability": 0.8},
                "confidence": 0.8,
            }
        )

    def _mock_real_debate_response_phase(self, *, system_prompt: str, user_prompt: str) -> str:
        agent_name = self._mock_real_debate_agent_name(system_prompt=system_prompt)
        answer = self._mock_real_debate_answer(agent_name)
        reply_to = {"A": "B", "B": "A", "C": "A"}.get(agent_name, "A")
        return json.dumps(
            {
                "agent": agent_name,
                "utterance_type": "RESPONSE",
                "reply_to": reply_to,
                "stance": "SUPPORT",
                "content": f"I agree with Agent {reply_to}'s reasoning.",
                "top1_candidate": {"name": answer, "probability": 0.8},
            }
        )

    def _mock_real_debate_vote(self, *, system_prompt: str, user_prompt: str) -> str:
        agent_name = self._mock_real_debate_agent_name(system_prompt=system_prompt)
        answer = self._mock_real_debate_answer(agent_name)
        return json.dumps(
            {
                "agent": agent_name,
                "utterance_type": "VOTE",
                "vote": {"type": "GUESS", "content": answer},
                "abstain": False,
                "top1_candidate": {"name": answer, "probability": 0.8},
            }
        )

    def _mock_mas_update_response(self, *, user_prompt: str) -> str:
        agent_name = _extract_field(user_prompt, "You are Agent ") or "A"
        current_answer = _extract_field(user_prompt, "Your current answer:\n") or "triangle"
        return json.dumps(
            {
                "agent": agent_name,
                "top1_candidate": {"name": current_answer, "probability": 0.75},
                "proposal": {"type": "GUESS", "content": current_answer},
            }
        )

    def _mock_mas_revise_response(self, *, user_prompt: str) -> str:
        return self._mock_mas_update_response(user_prompt=user_prompt)

    def _mock_single_reflect_response(self, *, user_prompt: str) -> str:
        current_line = _extract_field(user_prompt, "Your current answer: ") or "triangle"
        current_answer = current_line.split(" (probability:")[0].strip() or "triangle"
        is_final = "FINAL ROUND" in user_prompt
        # Mock: autonomous submit on round 2; otherwise continue until forced submit on round 5.
        submit = "Round 2/" in user_prompt and not is_final
        return json.dumps(
            {
                "top1_candidate": {"name": current_answer, "probability": 0.8},
                "proposal": {"type": "GUESS", "content": current_answer},
                "submit": submit,
                "reflection": "Re-checked the problem.",
            }
        )

    def _mock_mas_agent_response(self, *, user_prompt: str) -> str:
        agent_name = _extract_field(user_prompt, "You are Agent ") or "A"
        if config.MAS_GUESS_ONLY:
            candidates = ["triangle", "circle", "Pythagorean theorem"]
            pick = candidates[{"A": 0, "B": 1, "C": 2}.get(agent_name, 0)]
            return json.dumps(
                {
                    "agent": agent_name,
                    "top1_candidate": {"name": pick, "probability": 0.6},
                    "proposal": {"type": "GUESS", "content": pick},
                }
            )

        turn_count = user_prompt.count("Turn ")
        if turn_count >= 2:
            return json.dumps(
                {
                    "agent": agent_name,
                    "top5_candidates": [
                        {"name": "Deer", "probability": 0.55},
                        {"name": "Dog", "probability": 0.15},
                        {"name": "Cat", "probability": 0.1},
                        {"name": "Horse", "probability": 0.1},
                        {"name": "Bird", "probability": 0.1},
                    ],
                    "proposal": {"type": "GUESS", "content": "Deer"},
                }
            )

        return json.dumps(
            {
                "agent": agent_name,
                "top5_candidates": [
                    {"name": "Deer", "probability": 0.2},
                    {"name": "Dog", "probability": 0.2},
                    {"name": "Cat", "probability": 0.2},
                    {"name": "Horse", "probability": 0.2},
                    {"name": "Bird", "probability": 0.2},
                ],
                "proposal": {
                    "type": "QUESTION",
                    "content": "Is it an animal?",
                },
            }
        )

    def _mock_debate_response(self, *, user_prompt: str) -> str:
        if config.MAS_GUESS_ONLY:
            discussion = [
                {
                    "agent": "A",
                    "position": "GUESS",
                    "content": "Triangle fits the problem best.",
                },
                {
                    "agent": "B",
                    "position": "GUESS",
                    "content": "Circle is plausible but triangle is stronger.",
                },
                {
                    "agent": "C",
                    "position": "GUESS",
                    "content": "After debate, triangle has the most support.",
                },
            ]
            return json.dumps(
                {
                    "action_distribution": {"GUESS": 1.0, "QUESTION": 0.0},
                    "candidate_distribution": [
                        {"name": "triangle", "probability": 0.6},
                        {"name": "circle", "probability": 0.25},
                        {"name": "Pythagorean theorem", "probability": 0.15},
                    ],
                    "question_ranking": [],
                    "discussion": discussion,
                    "consensus": True,
                    "final_action": {"type": "GUESS", "content": "triangle"},
                }
            )

        turn_count = user_prompt.count("Turn ")
        discussion = [
            {
                "agent": "A",
                "position": "QUESTION",
                "content": "We still lack evidence; ask a broad narrowing question.",
            },
            {
                "agent": "B",
                "position": "QUESTION",
                "content": "Uncertainty is high; another question is safer now.",
            },
            {
                "agent": "C",
                "position": "QUESTION",
                "content": "I prefer one more yes/no question before guessing.",
            },
        ]
        if turn_count >= 2:
            discussion = [
                {
                    "agent": "A",
                    "position": "GUESS",
                    "content": "Deer is my top candidate with enough confidence.",
                },
                {
                    "agent": "B",
                    "position": "GUESS",
                    "content": "Deer leads the pool; guessing now is reasonable.",
                },
                {
                    "agent": "C",
                    "position": "GUESS",
                    "content": "I support guessing Deer this round.",
                },
            ]
            return json.dumps(
                {
                    "action_distribution": {"GUESS": 0.8, "QUESTION": 0.2},
                    "candidate_distribution": [
                        {"name": "Deer", "probability": 0.55},
                        {"name": "Dog", "probability": 0.15},
                        {"name": "Cat", "probability": 0.1},
                        {"name": "Horse", "probability": 0.1},
                        {"name": "Bird", "probability": 0.1},
                    ],
                    "question_ranking": [
                        {"question": "Is it an animal?", "score": 0.2},
                    ],
                    "discussion": discussion,
                    "consensus": True,
                    "final_action": {"type": "GUESS", "content": "Deer"},
                }
            )

        return json.dumps(
            {
                "action_distribution": {"GUESS": 0.1, "QUESTION": 0.9},
                "candidate_distribution": [
                    {"name": "Deer", "probability": 0.2},
                    {"name": "Dog", "probability": 0.2},
                    {"name": "Cat", "probability": 0.2},
                    {"name": "Horse", "probability": 0.2},
                    {"name": "Bird", "probability": 0.2},
                ],
                "question_ranking": [
                    {"question": "Is it an animal?", "score": 0.9},
                    {"question": "Is it alive?", "score": 0.1},
                ],
                "discussion": discussion,
                "consensus": True,
                "final_action": {"type": "QUESTION", "content": "Is it an animal?"},
            }
        )


def _extract_field(text: str, label: str) -> str:
    if label not in text:
        return ""
    part = text.split(label, 1)[1]
    return part.strip().splitlines()[0].strip()
