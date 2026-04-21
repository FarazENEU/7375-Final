"""
Crew and task definitions.
Sequential pipeline: Curator → Recommender → Analyst.
Each task's output is passed as context to the next.
Memory is backed by Google Gemini (LLM analysis + embeddings) via the
unified Memory class — no OpenAI key required.
"""

import json
import os
import re
import time

from crewai import Crew, Task
from crewai.memory.unified_memory import Memory
from dotenv import load_dotenv

from agents import curator, recommender, analyst, llm as _agent_llm

load_dotenv()


# ── Rate-limit retry wrapper ──────────────────────────────────────────────────
# When a 429 is returned, the response body contains the exact number of
# seconds to wait (retryDelay field). We read that and sleep precisely that
# long before retrying, instead of using a fixed sleep.

def _make_rate_aware(llm_obj, label: str = "llm", max_retries: int = 8) -> None:
    """Wrap llm_obj.call() to auto-retry on 429 (using response retry delay)
    and on empty/None responses (which Gemini occasionally returns right after
    a rate-limit window clears)."""
    _original = llm_obj.call

    def _call(*args, **kwargs):
        for attempt in range(max_retries):
            try:
                result = _original(*args, **kwargs)
                if not result and attempt < max_retries - 1:
                    print(f"  [{label}] empty response (soft throttle) — sleeping 15s (attempt {attempt + 1}/{max_retries})")
                    time.sleep(15)
                    continue
                return result
            except Exception as e:
                msg = str(e)
                _rate_keywords = ("429", "RESOURCE_EXHAUSTED", "RateLimitError",
                                  "rate_limit_exceeded", "Rate limit", "rate limit")
                if not any(k in msg for k in _rate_keywords):
                    raise
                if attempt == max_retries - 1:
                    raise
                # Parse "12m45.5s" or "45.5s" or retryDelay JSON field
                delay = None
                mm = re.search(r'try again in (?:(\d+)m)?(\d+(?:\.\d+)?)(ms|s)', msg, re.IGNORECASE)
                if mm:
                    mins = int(mm.group(1)) if mm.group(1) else 0
                    secs = float(mm.group(2)) / (1000 if mm.group(3) == "ms" else 1)
                    delay = mins * 60 + secs + 5
                if delay is None:
                    md = re.search(r'retryDelay["\s:]+(\d+(?:\.\d+)?)s', msg)
                    delay = float(md.group(1)) + 5 if md else 120
                if label != "memory":
                    reason_m = re.search(r'"message"\s*:\s*"([^"]{0,300})', msg)
                    reason_str = reason_m.group(1) if reason_m else msg[:300]
                    print(f"  [{label}] 429 — sleeping {delay:.0f}s (attempt {attempt + 1}/{max_retries}) | {reason_str}")
                time.sleep(delay)

    llm_obj.call = _call


# Wrap the shared agent LLM (used by Curator, Recommender, Analyst)
_make_rate_aware(_agent_llm, label="agent")

# ── Gemini-backed memory (LLM analysis + embeddings, no OpenAI) ───────────────
_crew_memory = Memory(
    llm="groq/llama-3.1-8b-instant",
    embedder={
        "provider": "sentence-transformer",
        "config": {
            "model": "all-MiniLM-L6-v2",
        },
    },
)

# Wrap the memory LLM too (analyze_query / extract_memories / analyze_for_save
# all call this LLM internally, so one wrap covers all three paths)
_make_rate_aware(_crew_memory._llm, label="memory")

# analyze.py's function_calling path returns model_dump_json() (a JSON string) and then
# calls model_validate() on it directly — Pydantic rejects a str. The plain-text path
# correctly calls json.loads() first. Force it by reporting no function_calling support.
_crew_memory._llm.supports_function_calling = lambda: False

# Groq often wraps JSON in markdown code fences (```json ... ```) which breaks
# json.loads() in analyze.py with "Expecting value at char 0". Strip fences here.
_mem_llm_call = _crew_memory._llm.call

def _clean_memory_response(*args, **kwargs):
    # Inject JSON-only instruction into the system message so Groq doesn't return prose
    if args and isinstance(args[0], list):
        msgs = []
        for m in args[0]:
            if m.get("role") == "system":
                msgs.append({**m, "content": m["content"] +
                             "\n\nRESPOND WITH ONLY A RAW JSON OBJECT. "
                             "NO MARKDOWN. NO CODE FENCES. NO PROSE. JUST JSON."})
            else:
                msgs.append(m)
        args = (msgs,) + args[1:]

    result = _mem_llm_call(*args, **kwargs)

    if isinstance(result, str):
        s = result.strip()
        # Strip markdown code fences
        if s.startswith("```"):
            lines = s.splitlines()
            start = 1
            end = len(lines) - 1 if lines[-1].strip().startswith("```") else len(lines)
            s = "\n".join(lines[start:end]).strip()
        # Fallback: extract first {...} block from prose
        if not s.startswith("{"):
            m = re.search(r'\{.*\}', s, re.DOTALL)
            s = m.group(0) if m else s
        # Fix scope paths: LLM often returns "'/strategy'" (extra quotes) which
        # produces invalid SQL in LanceDB (scope LIKE ''/strategy'%')
        try:
            data = json.loads(s)
            if isinstance(data, dict) and "suggested_scope" in data:
                scope = str(data["suggested_scope"]).strip("'\"").strip()
                data["suggested_scope"] = scope if scope.startswith("/") else "/" + scope
            s = json.dumps(data)
        except (json.JSONDecodeError, TypeError):
            pass
        result = s
    return result

_crew_memory._llm.call = _clean_memory_response

# ── Task 1: Strategy (Curator) ────────────────────────────────────────────────
def make_crew():
    """Return a fresh Crew with new agents and tasks each session.
    The shared _crew_memory object persists so LanceDB cross-session memory works.
    """
    from agents import llm
    from tools import get_user_history, detect_mood, recommend_song, sequence_playlist, evaluate_session, update_preferences
    from crewai import Agent, Task

    _curator = Agent(
        role="Curator", goal="Set genre strategy for the session.", backstory="Music curator.",
        tools=[get_user_history, detect_mood], llm=llm, max_iter=4, max_rpm=10,
        allow_delegation=False, verbose=False,
    )
    _recommender = Agent(
        role="Recommender", goal="Select songs using RL tools.", backstory="DJ using bandit and policy models.",
        tools=[recommend_song, sequence_playlist], llm=llm, max_iter=5, max_rpm=10,
        allow_delegation=False, verbose=False,
    )
    _analyst = Agent(
        role="Analyst", goal="Score session and update preferences.", backstory="Behavioral analyst.",
        tools=[evaluate_session, update_preferences], llm=llm, max_iter=5, max_rpm=10,
        allow_delegation=False, verbose=False,
    )

    _strategy = Task(
        description=(
            "Context: {context}\n"
            "1. Call get_user_history(n='5').\n"
            "2. Call detect_mood(history='current').\n"
            "3. Output a genre strategy (no song titles)."
        ),
        expected_output="1-2 sentence strategy: opening genre, arc, what to avoid. Genre names only, no song titles.",
        agent=_curator,
    )
    _recommend = Task(
        description=(
            "Session {session_num}. Each session requires NEW songs — memory shows past sessions only and cannot be used as answers.\n"
            "Make these tool calls in order:\n"
            "1. sequence_playlist('session {session_num}')\n"
            "2. recommend_song('session {session_num} song 1')\n"
            "3. recommend_song('session {session_num} song 2')\n"
            "4. recommend_song('session {session_num} song 3')\n"
            "Report the 3 songs exactly as the tools return them."
        ),
        expected_output="Numbered list of 3 songs: title, genre, mood, action, reward, selection mode.",
        agent=_recommender,
        context=[_strategy],
    )
    _analysis = Task(
        description=(
            "IMMEDIATELY call evaluate_session('session_{session_num}') — no text before the tool call.\n"
            "Then call update_preferences with the top genre from the evaluation.\n"
            "Report the listen/skip/replay rates and top genre the tool returned."
        ),
        expected_output="Listen/skip/replay rates, top genre, one recommendation.",
        agent=_analyst,
        context=[_recommend],
    )

    return Crew(
        agents=[_curator, _recommender, _analyst],
        tasks=[_strategy, _recommend, _analysis],
        verbose=False,
        process="sequential",
        memory=_crew_memory,
    )
