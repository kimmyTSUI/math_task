"""Single-agent geometry problem solver with self-reflection."""

from __future__ import annotations

from typing import Any

import config
from agents.llm_client import LLMClient
from prompts.singlePrompt import single_system_prompt, single_user_prompt
from prompts.singlePrompt_geometry import (
    single_system_prompt as geometry_system_prompt,
    single_user_prompt as geometry_user_prompt,
)
from prompts.singlePrompt_mathverse_mc import (
    single_system_prompt as mathverse_mc_system_prompt,
    single_user_prompt as mathverse_mc_user_prompt,
)
from prompts.singlePrompt_person import (
    single_system_prompt as person_system_prompt,
    single_user_prompt as person_user_prompt,
)
from prompts.singleReflectPrompt_geometry import (
    single_reflect_system_prompt as geometry_reflect_system_prompt,
    single_reflect_user_prompt as geometry_reflect_user_prompt,
)
from prompts.singleReflectPrompt_mathverse_mc import (
    single_reflect_system_prompt as mathverse_mc_reflect_system_prompt,
    single_reflect_user_prompt as mathverse_mc_reflect_user_prompt,
)
from utils.guess_rules import merge_aliases_within_distribution
from utils.history import GameHistory
from utils.parser import ParseError, parse_agent_proposal


_PARSE_RETRY_HINT = (
    "\n\nYour previous reply was not valid JSON. "
    "Output ONE compact JSON object only (no markdown, no extra text). "
    'proposal must be {"type": "GUESS", "content": "<answer>"}. '
    "If you include reflection, keep it under 15 words on a single line."
)


def _guess_only_mode() -> bool:
    return config.MAS_GUESS_ONLY


def _uses_self_reflection(sample_id: str) -> bool:
    return _guess_only_mode() or sample_id.startswith("geometry_")


def _prompts_for_sample(sample_id: str) -> tuple[str, str]:
    if sample_id.startswith("geometry_mathverse_mc_"):
        return mathverse_mc_system_prompt, mathverse_mc_user_prompt
    if sample_id.startswith("geometry_") or _guess_only_mode():
        return geometry_system_prompt, geometry_user_prompt
    if sample_id.startswith("person_") or sample_id.startswith("celebs_"):
        return person_system_prompt, person_user_prompt
    return single_system_prompt, single_user_prompt


def _reflect_prompts_for_sample(sample_id: str) -> tuple[str, str]:
    if sample_id.startswith("geometry_mathverse_mc_"):
        return mathverse_mc_reflect_system_prompt, mathverse_mc_reflect_user_prompt
    return geometry_reflect_system_prompt, geometry_reflect_user_prompt


def _format_previous_attempts(reflection_rounds: list[dict[str, Any]]) -> str:
    if not reflection_rounds:
        return "None."
    lines: list[str] = []
    for entry in reflection_rounds:
        top1 = entry.get("top1_answer") or {}
        answer = str(top1.get("answer", "")).strip()
        probability = top1.get("probability")
        submit = entry.get("submit", False)
        forced = entry.get("forced_submit", False)
        status = "submitted" if submit and not forced else (
            "forced_submit" if forced else "continued"
        )
        lines.append(
            f"Round {entry['round_id']}: answer={answer!r}, "
            f"probability={probability}, status={status}"
        )
    return "\n".join(lines)


def _final_round_instruction(*, round_id: int, max_rounds: int) -> str:
    if round_id == max_rounds:
        return (
            f"IMPORTANT — FINAL ROUND ({round_id}/{max_rounds}): "
            "This is your last chance to reflect. "
            "If you are confident, set submit to true. "
            "Otherwise your current answer will be submitted automatically."
        )
    return (
        f"Round {round_id}/{max_rounds}. "
        "If you are confident and do not want to update, set submit to true. "
        "Otherwise set submit to false and provide your revised answer."
    )


def _answer_record(answer: str, probability: float) -> dict[str, Any]:
    return {"answer": answer.strip(), "probability": float(probability)}


def _build_solve_result(
    *,
    sample_id: str,
    method: str,
    problem: str,
    image_path: str,
    ground_truth: str,
    model_answer: str | None,
    model_probability: float | None = None,
    solve_log: dict[str, Any] | None = None,
    error: dict[str, str] | None = None,
) -> dict[str, Any]:
    return {
        "sample_id": sample_id,
        "method": method,
        "problem": problem,
        "image_path": image_path,
        "ground_truth": ground_truth,
        "model_answer": model_answer,
        "model_probability": model_probability,
        "solve_log": solve_log or {},
        "error": error,
    }


class SingleAgent:
    """Problem solver with optional self-reflection (up to MAX_DEBATE_ROUNDS)."""

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm_client = llm_client or LLMClient(
            model=config.LLM_MODEL,
            temperature=config.LLM_TEMPERATURE,
        )

    def _chat_parse_proposal(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        image_path: str = "",
        max_parse_retries: int = 2,
    ) -> dict[str, Any]:
        prompt = user_prompt.strip()
        last_error: ParseError | None = None
        for attempt in range(max_parse_retries + 1):
            raw = self.llm_client.chat(
                system_prompt=system_prompt.strip(),
                user_prompt=prompt,
                image_path=image_path or None,
            )
            try:
                return parse_agent_proposal(raw)
            except ParseError as exc:
                last_error = exc
                if attempt >= max_parse_retries:
                    break
                prompt = (
                    f"{user_prompt.strip()}{_PARSE_RETRY_HINT}\n"
                    f"Parser error: {exc}"
                )
        assert last_error is not None
        raise last_error

    def _proposal_from_parsed(
        self,
        parsed: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        merged_top5 = merge_aliases_within_distribution(parsed["top5_candidates"])
        top1 = merged_top5[0] if merged_top5 else parsed["top1"]
        internal_outputs = {
            "top1_answer": _answer_record(top1["name"], top1["probability"]),
        }
        if parsed.get("reflection"):
            internal_outputs["reflection"] = parsed["reflection"]
        final_action = self._apply_action_rules(parsed, merged_top5)
        return internal_outputs, final_action

    def propose(
        self,
        history: GameHistory,
        *,
        sample_id: str,
        problem: str = "",
        image_path: str = "",
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Return (internal_outputs, final_action) for the initial solve round."""
        system_prompt, user_prompt_template = _prompts_for_sample(sample_id)
        if _guess_only_mode() or sample_id.startswith("geometry_"):
            user_prompt = user_prompt_template.format(
                problem_text=problem or "No problem text provided.",
                previous_attempts_text="None.",
            )
        else:
            user_prompt = user_prompt_template.format(
                history_text=history.format_history_text(),
            )
        parsed = self._chat_parse_proposal(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            image_path=image_path,
        )
        internal_outputs, final_action = self._proposal_from_parsed(parsed)
        return internal_outputs, final_action

    def reflect(
        self,
        *,
        sample_id: str,
        problem: str,
        image_path: str,
        round_id: int,
        reflection_rounds: list[dict[str, Any]],
        is_final_round: bool,
    ) -> tuple[dict[str, Any], dict[str, Any], bool, bool]:
        """Return (internal_outputs, final_action, submit, forced_submit)."""
        system_prompt, user_prompt_template = _reflect_prompts_for_sample(sample_id)
        last_round = reflection_rounds[-1]
        top1 = last_round.get("top1_answer") or {}
        current_answer = str(top1.get("answer", "")).strip()
        current_probability = top1.get("probability", 0.0)

        user_prompt = user_prompt_template.format(
            problem_text=problem or "No problem text provided.",
            current_answer=current_answer or "unknown",
            current_probability=current_probability,
            previous_attempts_text=_format_previous_attempts(reflection_rounds),
            final_round_instruction=_final_round_instruction(
                round_id=round_id,
                max_rounds=config.MAX_DEBATE_ROUNDS,
            ),
        )
        parsed = self._chat_parse_proposal(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            image_path=image_path,
        )
        internal_outputs, final_action = self._proposal_from_parsed(parsed)
        autonomous_submit = bool(parsed.get("submit", False))
        forced_submit = is_final_round and not autonomous_submit
        submit = autonomous_submit or forced_submit
        return internal_outputs, final_action, submit, forced_submit

    @staticmethod
    def _apply_action_rules(
        internal: dict[str, Any],
        merged_top5: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Only block GUESS when merged top1 is below threshold; never force GUESS."""
        top1 = merged_top5[0] if merged_top5 else internal["top1"]
        proposal = dict(internal["proposal"])

        if _guess_only_mode():
            proposal["type"] = "GUESS"
            if not proposal["content"]:
                proposal["content"] = str(top1["name"]).strip()
            return proposal

        if (
            proposal["type"] == "GUESS"
            and top1["probability"] < config.GUESS_CONFIDENCE_THRESHOLD
        ):
            proposal = {
                "type": "QUESTION",
                "content": f"Is the hidden entity {top1['name']}?",
            }

        return proposal

    def _extract_model_answer(
        self,
        internal_outputs: dict[str, Any],
        final_action: dict[str, Any],
    ) -> tuple[str, float | None]:
        content = str(final_action.get("content", "")).strip()
        top1 = internal_outputs.get("top1_answer") or {}
        top1_name = str(top1.get("answer", "")).strip()
        answer = content or top1_name
        probability = top1.get("probability")
        return answer, float(probability) if probability is not None else None

    def _play_with_reflection(
        self,
        sample_id: str,
        hidden_entity: str,
        *,
        problem: str = "",
        image_path: str = "",
    ) -> dict[str, Any]:
        history = GameHistory()
        reflection_rounds: list[dict[str, Any]] = []
        internal_outputs: dict[str, Any] = {}
        final_action: dict[str, Any] = {}
        autonomous_submit = False
        fallback_used = False
        submitted_at_round: int | None = None

        for round_id in range(1, config.MAX_DEBATE_ROUNDS + 1):
            is_final_round = round_id == config.MAX_DEBATE_ROUNDS

            if round_id == 1:
                internal_outputs, final_action = self.propose(
                    history,
                    sample_id=sample_id,
                    problem=problem,
                    image_path=image_path,
                )
                submit = False
                forced_submit = False
            else:
                internal_outputs, final_action, submit, forced_submit = self.reflect(
                    sample_id=sample_id,
                    problem=problem,
                    image_path=image_path,
                    round_id=round_id,
                    reflection_rounds=reflection_rounds,
                    is_final_round=is_final_round,
                )

            round_log: dict[str, Any] = {
                "round_id": round_id,
                "top1_answer": internal_outputs.get("top1_answer"),
                "final_action": final_action,
                "submit": submit,
                "forced_submit": forced_submit,
            }
            if internal_outputs.get("reflection"):
                round_log["reflection"] = internal_outputs["reflection"]
            reflection_rounds.append(round_log)

            if round_id > 1 and submit and not forced_submit:
                autonomous_submit = True
                submitted_at_round = round_id
                break

            if is_final_round:
                if not autonomous_submit:
                    fallback_used = True
                    submitted_at_round = round_id
                break

        model_answer, model_probability = self._extract_model_answer(
            internal_outputs,
            final_action,
        )
        return _build_solve_result(
            sample_id=sample_id,
            method=config.METHOD_SINGLE_AGENT,
            problem=problem,
            image_path=image_path,
            ground_truth=hidden_entity,
            model_answer=model_answer or None,
            model_probability=model_probability,
            solve_log={
                "reflection_rounds": reflection_rounds,
                "max_reflection_rounds": config.MAX_DEBATE_ROUNDS,
                "autonomous_submit": autonomous_submit,
                "fallback_used": fallback_used,
                "submitted_at_round": submitted_at_round,
                "top1_answer": internal_outputs.get("top1_answer"),
                "final_action": final_action,
            },
        )

    def play(
        self,
        sample_id: str,
        hidden_entity: str,
        *,
        problem: str = "",
        image_path: str = "",
    ) -> dict[str, Any]:
        """Run one sample and return a solve result."""
        if not _uses_self_reflection(sample_id):
            return self._play_oneshot(
                sample_id=sample_id,
                hidden_entity=hidden_entity,
                problem=problem,
                image_path=image_path,
            )
        return self._play_with_reflection(
            sample_id=sample_id,
            hidden_entity=hidden_entity,
            problem=problem,
            image_path=image_path,
        )

    def _play_oneshot(
        self,
        sample_id: str,
        hidden_entity: str,
        *,
        problem: str = "",
        image_path: str = "",
    ) -> dict[str, Any]:
        history = GameHistory()
        internal_outputs, final_action = self.propose(
            history,
            sample_id=sample_id,
            problem=problem,
            image_path=image_path,
        )
        model_answer, model_probability = self._extract_model_answer(
            internal_outputs,
            final_action,
        )
        return _build_solve_result(
            sample_id=sample_id,
            method=config.METHOD_SINGLE_AGENT,
            problem=problem,
            image_path=image_path,
            ground_truth=hidden_entity,
            model_answer=model_answer or None,
            model_probability=model_probability,
            solve_log={
                "top1_answer": internal_outputs.get("top1_answer"),
                "final_action": final_action,
            },
        )
