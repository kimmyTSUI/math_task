"""Public debate transcript for full-broadcast real debate."""

from __future__ import annotations

from typing import Any


class DebateTranscript:
    """Append-only public channel visible to all agents."""

    def __init__(self) -> None:
        self.entries: list[dict[str, Any]] = []

    def add(self, entry: dict[str, Any]) -> None:
        self.entries.append(entry)

    def extend(self, entries: list[dict[str, Any]]) -> None:
        self.entries.extend(entries)

    def format_for_prompt(self) -> str:
        if not self.entries:
            return "No debate utterances yet."

        lines: list[str] = []
        for entry in self.entries:
            utterance_type = entry.get("utterance_type", "UNKNOWN")
            agent = entry.get("agent", "?")

            if utterance_type == "POSITION":
                position = entry.get("position", "?")
                content = entry.get("content", "")
                rationale = entry.get("rationale", "")
                lines.append(f"[POSITION] Agent {agent} ({position}): {content}")
                if rationale:
                    lines.append(f"  Rationale: {rationale}")

            elif utterance_type == "RESPONSE":
                reply_to = entry.get("reply_to", "?")
                stance = entry.get("stance", "NEUTRAL")
                content = entry.get("content", "")
                lines.append(f"[RESPONSE] Agent {agent} -> Agent {reply_to} ({stance}): {content}")
                revised = entry.get("revised_proposal")
                if isinstance(revised, dict) and revised.get("content"):
                    lines.append(
                        f"  Revised proposal: {revised.get('type')} - {revised.get('content')}"
                    )

            elif utterance_type == "VOTE":
                if entry.get("abstain"):
                    lines.append(f"[VOTE] Agent {agent}: ABSTAIN")
                else:
                    vote = entry.get("vote") or {}
                    lines.append(
                        f"[VOTE] Agent {agent}: {vote.get('type', '?')} - {vote.get('content', '')}"
                    )

            else:
                lines.append(f"[{utterance_type}] Agent {agent}: {entry}")

            lines.append("")

        return "\n".join(lines).strip()

    def to_list(self) -> list[dict[str, Any]]:
        return list(self.entries)
