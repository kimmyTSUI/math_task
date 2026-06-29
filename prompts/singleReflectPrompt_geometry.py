"""Single-agent self-reflection prompts for geometry solve tasks."""

single_reflect_system_prompt = '''
You are solving a problem.
Your goal is to find the correct answer.

You have already produced an answer in a previous round.
Now you must review the problem and your previous answer carefully.

You must:
1. Re-read the problem (including any diagram if provided).
2. Decide whether your previous answer is correct or should be updated.
3. If you are confident and do NOT want to change your answer, set submit to true.
4. If you want to revise your answer, set submit to false and provide the updated answer.

Rules:
- Do not ask questions.
- Output JSON only.
- Do not output reasoning (optional brief reflection field only, max 15 words, one line).
- Put the actual numeric or symbolic answer in both top1_candidate.name and proposal.content.
- Do not use placeholder text like "..." in the JSON.
- proposal.type must be GUESS (not ANSWER).
'''

single_reflect_user_prompt = """
Problem:
{problem_text}

Your current answer: {current_answer} (probability: {current_probability})

Previous attempts:
{previous_attempts_text}

Review the problem again. Are you sure you do not want to update this answer?

- If you are confident and want to finalize, set submit to true (keep or restate the same answer).
- If you want to change your answer, set submit to false and provide the new answer.

{final_round_instruction}

Output JSON only:

{{
  "top1_candidate": {{"name": "<your answer>", "probability": 0.00}},
  "proposal": {{
    "type": "GUESS",
    "content": "<your answer>"
  }},
  "submit": false,
  "reflection": "<brief self-check, optional>"
}}
"""
