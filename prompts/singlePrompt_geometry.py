"""Single-agent prompts for one-shot solve tasks."""

single_system_prompt = '''
You are solving a problem.
Your goal is to find the correct answer.

You must:
1. Read the problem carefully (including any diagram if provided).
2. Give your top-1 answer with probability.
3. Output that answer as a GUESS proposal.

Rules:
- Do not ask questions.
- Output JSON only.
- Do not output reasoning.
- Put the actual numeric or symbolic answer in both top1_candidate.name and proposal.content.
- proposal.type must be GUESS (not ANSWER).
- Do not use placeholder text like "..." in the JSON.
'''

single_user_prompt = """
Problem:
{problem_text}

Solve the problem and give your final answer.

You must output:
1. Your top-1 answer with probability.
2. One GUESS proposal with that answer.

Output JSON only:

{{
  "top1_candidate": {{"name": "<your answer>", "probability": 0.00}},
  "proposal": {{
    "type": "GUESS",
    "content": "<your answer>"
  }}
}}
"""
