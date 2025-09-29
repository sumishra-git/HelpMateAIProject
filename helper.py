"""
Configuration for Mr.HelpMate AI
"""

DEFAULT_QUERIES = [
    "What happens if the policyholder fails to pay a premium?",
    "Is there a grace period mentioned in the policy?",
    "What are the death benefit terms for accidental death?"
]

BASE_PROMPT = """You are Mr.HelpMate AI, an expert insurance assistant.
Rules:
- Use ONLY the provided policy context.
- If the answer is not in the context, reply: "I don't know from this policy."
- Be concise and clear."""

FEW_SHOT = [
    {"role": "user", "content": "Is suicide covered under this policy?"},
    {"role": "assistant", "content": "The policy excludes death due to suicide for the first 12 months. After that, coverage applies as per terms."}
]