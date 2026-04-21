"""
Four-session demonstration of the CrewAI music recommendation system.

Run after training:
    python3 train.py   # generates policy_weights.pt + bandit_state.json
    python3 demo.py    # runs 4 sessions through the full multi-agent pipeline
"""

import logging
import os
import time
import warnings

# Suppress all noisy output before any imports
os.environ["CREWAI_TRACING_ENABLED"] = "false"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

warnings.filterwarnings("ignore")

for _noisy in (
    "opentelemetry.attributes",
    "crewai.memory.recall_flow",
    "crewai.memory.encoding_flow",
    "crewai.memory.unified_memory",
    "crewai.memory.analyze",
    "crewai.telemetry",
    "CrewAIEventsBus",
    "sentence_transformers",
    "transformers",
    "huggingface_hub",
):
    logging.getLogger(_noisy).setLevel(logging.CRITICAL)

import sys
_SUPPRESS = (
    "LOAD REPORT", "UNEXPECTED", "embeddings.position_ids",
    "unauthenticated requests", "HF_TOKEN", "FutureWarning",
    "CrewAIEventsBus", "Event pairing mismatch",
    "requirements are not met", "need to call the next tool",
    "Tracing Preference Saved", "Tracing has been disabled",
    "crewai traces enable", "CREWAI_TRACING_ENABLED",
    "Future Crew/Flow", "To enable tracing",
)
class _SilentFilter:
    def __init__(self, stream):
        self._stream = stream
    def write(self, msg):
        if not any(s in msg for s in _SUPPRESS):
            self._stream.write(msg)
    def flush(self):
        self._stream.flush()
    def __getattr__(self, name):
        return getattr(self._stream, name)
sys.stderr = _SilentFilter(sys.stderr)
sys.stdout = _SilentFilter(sys.stdout)

from tools import seed_session
from crew import make_crew

RATE_LIMIT_SLEEP = 30

SESSIONS = [
    "Brand new user, no listening history at all. Cold start.",
    "User just started their morning commute. Light history from yesterday.",
    "User has skipped the last 4 songs in a row. Seems frustrated.",
    "User just replayed the last song twice. Highly engaged.",
]


if __name__ == "__main__":
    print("Music Recommendation — CrewAI Demo")
    print("Agents: Curator → Recommender → Analyst")
    print("Model:  groq/meta-llama/llama-4-scout-17b-16e-instruct")
    print("RL models: Thompson Sampling bandit + REINFORCE policy gradient")
    print("Memory: CrewAI unified memory (Groq LLM + sentence-transformer embeddings)")
    print("="*64 + "\n")

    for i, context in enumerate(SESSIONS, 1):
        if i > 1:
            print(f"  (waiting {RATE_LIMIT_SLEEP}s for rate-limit window to reset...)\n")
            time.sleep(RATE_LIMIT_SLEEP)

        print(f"{'='*64}")
        print(f"  Session {i}: {context}")
        print(f"{'='*64}")

        seed_session(context)
        result = make_crew().kickoff(inputs={"context": context, "session_num": str(i)})

        print(result)
        print()

    print("Demo complete.")
