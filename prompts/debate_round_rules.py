"""Shared debate-round rules for MAS agent prompts."""

DEBATE_ROUND_RULES = """
- In debate rounds, you may receive proposals from other agents.
- You should review their proposals and then update or reaffirm your own proposal.
- Re-speaking does not mean you must change your answer. You may keep your proposal if it is still supported by the dialogue history.
- Do not copy other agents blindly. The problem and dialogue history are the strongest evidence.
""".strip()
