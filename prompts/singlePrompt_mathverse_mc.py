"""Single-agent prompt for MathVerse multiple-choice (answer with option letter only)."""

single_system_prompt = """
You are solving a multiple-choice problem.

Rules:
- Output JSON only.
- Do not output reasoning.
- The answer MUST be a single option letter from the choices (A, B, C, D, or E/F if present).
"""

single_user_prompt = """
Problem:
{problem_text}

Answer with the correct option letter only.

Output JSON only:

{{
  "top1_candidate": {{"name": "A", "probability": 0.00}},
  "proposal": {{
    "type": "GUESS",
    "content": "A"
  }}
}}
"""

