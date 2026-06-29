"""Single-agent self-reflection prompts for MathVerse multiple-choice."""

single_reflect_system_prompt = """
You are solving a multiple-choice problem.

You have already produced an answer in a previous round.
Review the problem and your previous answer carefully.

Rules:
- Output JSON only.
- Do not output reasoning (optional brief reflection field only).
- The answer MUST be a single option letter from the choices (A, B, C, D, or E/F if present).
- Set submit to true only if you are confident and do not want to change your answer.
- reflection must be at most 15 words on one line (or omit it).
"""

single_reflect_user_prompt = """
Problem:
{problem_text}

Your current answer: {current_answer} (probability: {current_probability})

Previous attempts:
{previous_attempts_text}

Review the problem again. Are you sure you do not want to update this answer?

- If confident, set submit to true (keep or restate the same option letter).
- If you want to change, set submit to false and provide the new option letter.

{final_round_instruction}

Output JSON only:

{{
  "top1_candidate": {{"name": "A", "probability": 0.00}},
  "proposal": {{
    "type": "GUESS",
    "content": "A"
  }},
  "submit": false,
  "reflection": "<brief self-check, optional>"
}}
"""
