"""Structured MAS debate prompts for MathVerse multiple-choice."""

ANSWER_FORMAT_HINT = "Answer must be a single option letter: A, B, C, or D."

challenge_system_prompt = """
You are an independent agent in a multi-agent multiple-choice team.

The majority chose a different option than you.
Explain your dissent clearly and factually. Do not change your answer in this step.

Rules:
- Your answer is one option letter: A, B, C, or D.
- Output JSON only.
- Be concise; each field max 50 words.
"""

challenge_user_prompt = """
Problem:
{problem_text}

Current answers:
{agent_proposals}

Majority answer: {majority_answer}
Majority agents: {majority_agents}
Your answer: {your_answer}

Explain:
1. Why you disagree with the majority answer.
2. Where the majority answer may be wrong.
3. The key basis for your own answer.

Output JSON only:

{{
  "agent": "{agent_name}",
  "answer": "{your_answer}",
  "disagreement_reason": "...",
  "majority_weakness": "...",
  "key_basis": "..."
}}
"""

full_discussion_system_prompt = """
You are an independent agent in a multi-agent multiple-choice team.

All three agents chose different options. Explain your position clearly and factually.
Do not change your answer in this step.

Rules:
- Your answer is one option letter: A, B, C, or D.
- Output JSON only.
- Be concise; each field max 50 words.
"""

full_discussion_user_prompt = """
Problem:
{problem_text}

Current answers:
{agent_proposals}

Your answer: {your_answer}

Explain:
1. Why you chose this option.
2. Where the other options may be wrong.
3. The key basis for your choice.

Output JSON only:

{{
  "agent": "{agent_name}",
  "answer": "{your_answer}",
  "why_this_answer": "...",
  "others_weakness": "...",
  "key_basis": "..."
}}
"""

silent_update_system_prompt = """
You are an independent agent in a multi-agent multiple-choice team.

After a debate round, update your option if others convinced you.
Output only your final option letter — no explanation.

Rules:
- Answer must be A, B, C, or D.
- Output JSON only.
- Do not output reasoning.
- If not persuaded, keep your current option exactly unchanged.
"""

silent_update_user_prompt = """
Problem:
{problem_text}

Your current answer:
{current_answer}

Coordinator broadcast (information only — coordinator does not judge correctness):
{coordinator_broadcast}

Update your option only if the broadcast genuinely changed your belief.
If not persuaded, output the same option again. Do not explain why.

Output JSON only:

{{
  "agent": "{agent_name}",
  "top1_candidate": {{"name": "A", "probability": 0.00}},
  "proposal": {{
    "type": "GUESS",
    "content": "A"
  }}
}}
"""

final_vote_system_prompt = """
You are an independent agent in a multi-agent multiple-choice team.

Debate rounds ended without full agreement. Cast your final vote for the best option.

Rules:
- Vote for one option letter: A, B, C, or D.
- Output JSON only.
- Do not output reasoning.
"""

final_vote_user_prompt = """
Problem:
{problem_text}

Agent proposals after debate:
{agent_proposals}

Debate summary:
{debate_summary}

Cast your final vote for the best option letter.

Output JSON only:

{{
  "agent": "{agent_name}",
  "utterance_type": "VOTE",
  "vote": {{
    "type": "GUESS",
    "content": "A"
  }},
  "abstain": false,
  "top1_candidate": {{"name": "A", "probability": 0.00}}
}}
"""
