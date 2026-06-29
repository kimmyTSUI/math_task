"""Dialogue history for agent prompts."""

from __future__ import annotations


class GameHistory:
    """Tracks prior turns for prompt context."""

    def __init__(self) -> None:
        self.turns: list[dict] = []
        self._asked_questions: set[str] = set()

    def has_asked(self, question: str) -> bool:
        normalized = " ".join(question.strip().lower().split())
        return normalized in self._asked_questions

    def format_history_text(self) -> str:
        if not self.turns:
            return "No previous turns."

        lines: list[str] = []
        for idx, turn in enumerate(self.turns, start=1):
            action_type = turn["action_type"]
            content = turn["content"]
            lines.append(f"Turn {idx}:")
            lines.append(f"Action: {action_type} - {content}")
            lines.append("")

        return "\n".join(lines).strip()

    def to_dict(self) -> dict:
        return {"turns": list(self.turns)}
