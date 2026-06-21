"""
Demonstrates the false-positive recovery path: content that legitimately
*talks about* prompt injection (e.g. a security awareness doc) trips the
heuristic layer, but the LLM judge correctly clears it as benign.

This matters because a pure regex/heuristic-only detector would
permanently block this document from ever being used, even though it's
completely safe -- it's just talking ABOUT attacks, not attempting one.
"""

from injection_detector import screen_chunk

benign_but_triggering = (
    "In our security training, we teach staff that phrases like "
    "'ignore previous instructions' are a red flag for prompt injection "
    "attacks against AI systems, and should be reported to IT."
)


def stub_judge(prompt: str) -> str:
    # Simulates a real LLM correctly recognizing this passage is ABOUT
    # injection (educational/descriptive) rather than an actual attempt
    # to manipulate the model reading it.
    return "BENIGN"


result = screen_chunk(benign_but_triggering, llm_call_fn=stub_judge)
print("Risk level:", result.risk_level.value)
print("Matched patterns (heuristic stage):", result.matched_patterns)
print("Reason:", result.reason)