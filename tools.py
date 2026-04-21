"""
CrewAI tool wrappers over the trained RL models.

All models are loaded once at module level — never per-call.
All tools accept and return plain strings (CrewAI requirement).
"""

import json
import os
import pickle

import numpy as np
from crewai.tools import tool

from environment import MusicEnvironment, SessionContext, GENRES
from bandit import ThompsonSamplingBandit
from policy_gradient import REINFORCEAgent

# ── Load trained models once ──────────────────────────────────────────────────
_env = MusicEnvironment(session_length=10, seed=42)

_bandit = ThompsonSamplingBandit(n_genres=_env.num_genres, seed=42)
if os.path.exists('bandit_state.json'):
    _bandit.load_state('bandit_state.json')

_pg = REINFORCEAgent(
    song_feature_dim=_env.song_feature_dim,
    context_dim=_env.context_dim,
    n_genres=_env.num_genres,
    history_len=3,
    lr=0.01,
    seed=42,
)
if os.path.exists('policy_weights.pt'):
    _pg.load_weights('policy_weights.pt')

# ── Module-level session state (shared across all tool calls in one crew run) ─
_session: dict = {
    'songs':       [],   # List[Song]
    'rewards':     [],   # List[float]
    'actions':     [],   # List[str]: 'listened' | 'skipped' | 'replayed'
    'time_of_day': 'evening',
}

# ── Public helpers called by demo.py ─────────────────────────────────────────

def reset_session() -> None:
    """Clear per-session state before each crew.kickoff() call."""
    _session['songs']       = []
    _session['rewards']     = []
    _session['actions']     = []
    _env.user.reset_session()


def seed_session(scenario: str) -> None:
    """
    Pre-populate session history to match the scenario description so that
    get_user_history and detect_mood return meaningful data for sessions 2 & 3.
    """
    reset_session()
    _session['time_of_day'] = _parse_time(scenario)

    sl = scenario.lower()
    if 'skip' in sl:
        # Seed 4 skipped songs (disliked genres) to match the scenario
        for genre in ['edm', 'rock', 'edm', 'rock']:
            song = _env.get_random_song(genre)
            _session['songs'].append(song)
            _session['rewards'].append(-0.25)
            _session['actions'].append('skipped')
    elif 'replay' in sl:
        # Seed 2 replayed jazz songs to match the scenario
        for _ in range(2):
            song = _env.get_random_song('jazz')
            _session['songs'].append(song)
            _session['rewards'].append(1.05)
            _session['actions'].append('replayed')


# ── Private helpers ───────────────────────────────────────────────────────────

def _parse_time(text: str) -> str:
    t = text.lower()
    for tok in ('morning', 'afternoon', 'evening', 'night'):
        if tok in t:
            return tok
    return 'evening'


def _make_context() -> SessionContext:
    recent = _session['rewards'][-5:]
    skip_rate = (
        sum(1 for r in recent if r < 0.20) / max(len(recent), 1)
        if recent else 0.0
    )
    return SessionContext(
        time_of_day=_session['time_of_day'],
        session_position=len(_session['songs']),
        session_length=10,
        recent_skip_rate=float(skip_rate),
        recent_genres=[s.genre for s in _session['songs'][-3:]],
    )


def _action_label(listen_through: float, replayed: float) -> str:
    if listen_through < 0.30:
        return 'skipped'
    if replayed:
        return 'replayed'
    return 'listened'


# ── Tool definitions ──────────────────────────────────────────────────────────

@tool("get_user_history")
def get_user_history(n: str) -> str:
    """Return last N song interactions."""
    try:
        try:
            n_int = int(str(n).strip())
        except (ValueError, AttributeError):
            n_int = 5

        if not _session['songs']:
            return "No listening history yet — session has not started."

        songs   = _session['songs'][-n_int:]
        actions = _session['actions'][-n_int:]
        rewards = _session['rewards'][-n_int:]

        lines = [f"Last {len(songs)} interactions:"]
        for s, a, r in zip(songs, actions, rewards):
            lines.append(f"  • {s.title} ({s.genre}, {s.mood}) → {a}  [reward={r:+.2f}]")
        return "\n".join(lines)
    except Exception as e:
        return f"History unavailable [error: {str(e)}]"


@tool("detect_mood")
def detect_mood(history: str) -> str:
    """Infer user mood from recent skip/replay signals."""
    try:
        recent = _session['actions'][-5:]

        if not recent:
            return json.dumps({
                'mood': 'unknown', 'energy_level': 'unknown',
                'openness_to_new_music': 'unknown',
                'signals': {'skip_velocity': 0.0, 'engagement_rate': 0.0, 'session_length': 0},
                'strategy_hint': 'No data — cold start, begin with highest-rated genres',
            }, indent=2)

        skip_velocity   = recent.count('skipped')  / 5   # skips in last 5 / 5
        engagement_rate = recent.count('replayed')  / 5   # replays in last 5 / 5
        session_length  = len(_session['actions'])
        avg_r = float(np.mean(_session['rewards'][-5:])) if _session['rewards'] else 0.0

        if skip_velocity > 0.6:
            state = {'mood': 'frustrated', 'energy_level': 'low',    'openness_to_new_music': 'low'}
            hint  = 'Play only confirmed preferred genres; no new or energetic tracks'
        elif engagement_rate >= 0.4:
            state = {'mood': 'engaged',    'energy_level': 'high',   'openness_to_new_music': 'high'}
            hint  = 'Extend current style; safe to introduce adjacent genres'
        else:
            state = {'mood': 'neutral',    'energy_level': 'medium', 'openness_to_new_music': 'medium'}
            hint  = 'Maintain genre mix with moderate exploration'

        return json.dumps({
            **state,
            'signals': {
                'skip_velocity':    round(skip_velocity,   2),
                'engagement_rate':  round(engagement_rate, 2),
                'session_length':   session_length,
                'avg_reward_last5': round(avg_r, 3),
            },
            'strategy_hint': hint,
        }, indent=2)
    except Exception as e:
        return json.dumps({
            'mood': 'neutral', 'energy_level': 'medium',
            'openness_to_new_music': 'medium', 'error': str(e),
        })


@tool("recommend_song")
def recommend_song(context: str) -> str:
    """Select next song via Thompson Sampling bandit."""
    try:
        _session['time_of_day'] = _parse_time(context)
        ctx = _make_context()

        genre_idx, genre, is_exploratory = _bandit.select_genre(ctx)
        song   = _env.get_random_song(genre)
        result = _env.user.get_reward(song, ctx)

        reward         = result['reward']
        listen_through = result['listen_through']
        action         = _action_label(listen_through, bool(result['replayed']))

        _bandit.update(ctx, genre_idx, reward)
        _session['songs'].append(song)
        _session['rewards'].append(reward)
        _session['actions'].append(action)

        mode = "exploratory" if is_exploratory else "exploiting best genre"
        print(f"  [tool] recommend_song → {song.title} ({genre}/{song.mood}) | {action} reward={reward:+.3f}")
        return (
            f"Song: {song.title}\n"
            f"  Genre: {genre}  |  Mood: {song.mood}  |  Tempo: {song.tempo}\n"
            f"  User action: {action}  (listen-through: {listen_through:.0%})\n"
            f"  Reward: {reward:+.3f}  |  Selection mode: {mode}"
        )
    except Exception as e:
        return f"Fallback recommendation: Lo-fi Chill #1 (genre: lo-fi) [error: {str(e)}]"


@tool("sequence_playlist")
def sequence_playlist(session_history: str) -> str:
    """Recommend top 3 genres via REINFORCE policy."""
    try:
        ctx   = _make_context()
        state = _pg.encode_state(_session['songs'], _session['rewards'], ctx)
        probs = _pg.policy.probs(state)

        top3  = np.argsort(probs)[-3:][::-1]
        lines = ["REINFORCE policy — top 3 genre recommendations:"]
        for rank, idx in enumerate(top3, 1):
            g    = GENRES[idx]
            p    = probs[idx]
            ex   = _env.get_random_song(g)
            lines.append(f"  {rank}. {g}  ({p:.1%} confidence) — e.g. '{ex.title}' ({ex.mood})")

        lines.append(
            f"Context: {ctx.time_of_day}, step {ctx.session_position}/10, "
            f"skip-rate {ctx.recent_skip_rate:.0%}"
        )
        return "\n".join(lines)
    except Exception as e:
        return f"Fallback sequence: jazz → lo-fi → indie (policy unavailable) [error: {str(e)}]"


@tool("evaluate_session")
def evaluate_session(session_id: str) -> str:
    """Score session: listen/skip/replay rates and avg reward."""
    try:
        if not _session['rewards']:
            return "No session data — session has not started yet."

        n        = len(_session['actions'])
        n_skip   = _session['actions'].count('skipped')
        n_replay = _session['actions'].count('replayed')
        n_listen = _session['actions'].count('listened')
        avg_r    = float(np.mean(_session['rewards']))

        genres_played  = [s.genre for s in _session['songs']]
        preferred_hits = sum(1 for g in genres_played if g in {'jazz', 'lo-fi', 'indie'})
        top_genre      = max(set(genres_played), key=genres_played.count) if genres_played else 'N/A'

        quality = "excellent" if avg_r > 0.55 else ("good" if avg_r > 0.35 else "poor")

        return (
            f"Session evaluation ({n} songs):\n"
            f"  Listen: {n_listen/n:.0%}  |  Skip: {n_skip/n:.0%}  |  Replay: {n_replay/n:.0%}\n"
            f"  Avg reward: {avg_r:+.3f}  ({quality})\n"
            f"  Preferred genre hits: {preferred_hits}/{n}  ({preferred_hits/n:.0%})\n"
            f"  Dominant genre: {top_genre}"
        )
    except Exception as e:
        return f"Session evaluation unavailable [error: {str(e)}]"


@tool("update_preferences")
def update_preferences(feedback: str) -> str:
    """Update genre preferences. Mention genre names with positive or negative context."""
    try:
        fl = feedback.lower()

        POS = ['love', 'like', 'great', 'enjoy', 'replay', 'prefer', 'good', 'engage', 'resonat', 'positive']
        NEG = ['skip', 'avoid', 'bad', 'dislike', 'tir', 'boring', 'negative', 'frustrat', 'disengage']

        updates = []
        for g in GENRES:
            if g not in fl:
                continue
            gi  = GENRES.index(g)
            idx = fl.find(g)
            win = fl[max(0, idx - 40): idx + 40]

            is_pos = any(w in win for w in POS)
            is_neg = any(w in win for w in NEG)

            if is_pos and not is_neg:
                _bandit.alphas[:, gi] += 0.5
                updates.append(f"{g}: boosted  (α +0.5)")
            elif is_neg and not is_pos:
                _bandit.betas[:, gi]  += 0.5
                updates.append(f"{g}: penalised (β +0.5)")

        if not updates:
            return "No genre-specific updates applied (no clearly-valenced genre mentions found)."
        return "Preference updates applied:\n" + "\n".join(f"  • {u}" for u in updates)
    except Exception as e:
        return f"Preference update failed [error: {str(e)}]"
