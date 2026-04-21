"""
Simulated music environment with a user that has hidden genre/mood/tempo preferences.
The agent must discover these preferences through interaction.

Hidden truth: user loves jazz + lo-fi, tolerates indie/pop, dislikes rock/EDM.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple

# ── Catalog constants ──────────────────────────────────────────────────────────
GENRES = ['jazz', 'lo-fi', 'indie', 'pop', 'rock', 'edm']
MOODS  = ['chill', 'melancholic', 'upbeat', 'energetic']
TEMPOS = ['slow', 'medium', 'fast']

SONGS_PER_GENRE = 10  # 60 songs total

# ── Hidden user preferences (agent must learn these) ──────────────────────────
USER_GENRE_PREF = {
    'jazz':  0.90,
    'lo-fi': 0.85,
    'indie': 0.70,
    'pop':   0.40,
    'rock':  0.30,
    'edm':   0.10,
}
USER_MOOD_PREF = {
    'chill':      0.85,
    'melancholic': 0.70,
    'upbeat':     0.50,
    'energetic':  0.30,
}
USER_TEMPO_PREF = {
    'slow':   0.80,
    'medium': 0.60,
    'fast':   0.30,
}

# User is most engaged in the evenings
TIME_ENGAGEMENT = {
    'morning':   0.70,
    'afternoon': 0.80,
    'evening':   1.00,
    'night':     0.90,
}

PREFERRED_GENRES = {'jazz', 'lo-fi', 'indie'}  # used by orchestrator for hit-rate metric


# ── Data classes ──────────────────────────────────────────────────────────────
@dataclass
class Song:
    song_id:   int
    title:     str
    genre:     str
    mood:      str
    tempo:     str
    genre_idx: int
    mood_idx:  int
    tempo_idx: int

    def feature_vector(self) -> np.ndarray:
        """One-hot encoding: 6 genre + 4 mood + 3 tempo = 13 dims."""
        return np.concatenate([
            np.eye(len(GENRES))[self.genre_idx],
            np.eye(len(MOODS))[self.mood_idx],
            np.eye(len(TEMPOS))[self.tempo_idx],
        ])  # shape (13,)

    @property
    def feature_dim(self) -> int:
        return len(GENRES) + len(MOODS) + len(TEMPOS)  # 13


@dataclass
class SessionContext:
    time_of_day:      str         # morning / afternoon / evening / night
    session_position: int         # 0-indexed step within session
    session_length:   int         # total planned steps
    recent_skip_rate: float       # fraction of last 5 songs skipped
    recent_genres:    List[str]   # last 3 genres played

    def to_vector(self) -> np.ndarray:
        """
        Encodes context as 8-dim vector:
          [time_one_hot(4), session_phase(3), recent_skip_rate(1)]
        """
        time_oh = np.eye(4)[['morning', 'afternoon', 'evening', 'night'].index(self.time_of_day)]
        pos_norm = self.session_position / max(self.session_length - 1, 1)
        phase = np.array([
            float(pos_norm < 0.33),           # early
            float(0.33 <= pos_norm < 0.66),   # mid
            float(pos_norm >= 0.66),          # late
        ])
        return np.concatenate([time_oh, phase, [self.recent_skip_rate]])  # shape (8,)

    @property
    def context_dim(self) -> int:
        return 8


# ── Simulated user ─────────────────────────────────────────────────────────────
class SimulatedUser:
    """
    Stochastic user model. Generates per-song rewards based on hidden preferences.
    Rewards are noisy so the agent cannot trivially memorise them.
    """

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.genre_prefs = USER_GENRE_PREF.copy()
        self.mood_prefs  = USER_MOOD_PREF.copy()
        self.tempo_prefs = USER_TEMPO_PREF.copy()
        self.listening_history: List[Tuple['Song', float]] = []

    def get_reward(self, song: 'Song', context: SessionContext) -> Dict[str, float]:
        """
        Returns a dict with reward and diagnostic signals.
        Reward ∈ [-0.5, 1.3]:  listen_through dominant, skip penalises, replay bonuses.
        """
        # Weighted feature match against hidden preferences
        genre_score = self.genre_prefs[song.genre]
        mood_score  = self.mood_prefs[song.mood]
        tempo_score = self.tempo_prefs[song.tempo]
        base_score  = 0.60 * genre_score + 0.25 * mood_score + 0.15 * tempo_score

        # Time-of-day modulation
        time_mult = TIME_ENGAGEMENT[context.time_of_day]

        # Fatigue: repeated disliked genres erode engagement
        fatigue = 0.0
        if context.recent_genres:
            n_disliked = sum(1 for g in context.recent_genres if self.genre_prefs[g] < 0.4)
            fatigue = n_disliked * 0.05

        # Diversity bonus: a genre change is refreshing
        diversity_bonus = 0.05 if (context.recent_genres and song.genre not in context.recent_genres) else 0.0

        p_engage = float(np.clip(base_score * time_mult - fatigue + diversity_bonus, 0.05, 0.97))

        # Stochastic listen-through in [0,1] drawn from a Beta centred on p_engage
        listen_through = float(self.rng.beta(p_engage * 5 + 0.5, (1 - p_engage) * 5 + 0.5))
        skipped  = float(listen_through < 0.30)
        replayed = float(listen_through > 0.85 and self.rng.random() < 0.30)

        reward = float(np.clip(listen_through - 0.5 * skipped + 0.3 * replayed, -0.5, 1.3))
        self.listening_history.append((song, reward))

        return {
            'reward':        reward,
            'listen_through': listen_through,
            'skipped':       skipped,
            'replayed':      replayed,
            'p_engage':      p_engage,
        }

    def reset_session(self):
        self.listening_history = []


# ── Environment ────────────────────────────────────────────────────────────────
class MusicEnvironment:
    """
    RL environment.  Interface:
      ctx = env.reset()
      reward, done, next_ctx, info = env.step(song)
    """

    def __init__(self, session_length: int = 10, seed: int = 42):
        self.session_length = session_length
        self.rng  = np.random.default_rng(seed)
        self.user = SimulatedUser(seed=seed)

        self.songs = self._build_catalog()
        self.songs_by_genre: Dict[str, List[Song]] = {g: [] for g in GENRES}
        for s in self.songs:
            self.songs_by_genre[s.genre].append(s)

        # Session state
        self.current_session: List[Song]  = []
        self.current_rewards: List[float] = []
        self.session_time:    str         = 'evening'
        self.episode:         int         = 0

    # ── catalog construction ────────────────────────────────────────────────
    def _build_catalog(self) -> List[Song]:
        songs = []
        sid = 0
        for gi, genre in enumerate(GENRES):
            for _ in range(SONGS_PER_GENRE):
                mi = int(self.rng.integers(len(MOODS)))
                ti = int(self.rng.integers(len(TEMPOS)))
                songs.append(Song(
                    song_id=sid,
                    title=f"{genre.capitalize()} Track {sid:03d}",
                    genre=genre, mood=MOODS[mi], tempo=TEMPOS[ti],
                    genre_idx=gi, mood_idx=mi, tempo_idx=ti,
                ))
                sid += 1
        return songs

    # ── RL interface ────────────────────────────────────────────────────────
    def reset(self) -> SessionContext:
        """Start a new session; returns initial context."""
        self.user.reset_session()
        self.current_session = []
        self.current_rewards = []
        times = ['morning', 'afternoon', 'evening', 'night']
        self.session_time = times[int(self.rng.integers(4))]
        self.episode += 1
        return self._make_context()

    def step(self, song: Song) -> Tuple[float, bool, SessionContext, Dict]:
        """Play a song; returns (reward, done, next_context, info)."""
        context = self._make_context()
        info    = self.user.get_reward(song, context)
        reward  = info['reward']

        self.current_session.append(song)
        self.current_rewards.append(reward)

        done         = len(self.current_session) >= self.session_length
        next_context = self._make_context()
        return reward, done, next_context, info

    # ── helpers ─────────────────────────────────────────────────────────────
    def _make_context(self) -> SessionContext:
        recent_rewards = self.current_rewards[-5:]
        skip_rate = (
            sum(1 for r in recent_rewards if r < 0.20) / max(len(recent_rewards), 1)
            if recent_rewards else 0.0
        )
        return SessionContext(
            time_of_day=self.session_time,
            session_position=len(self.current_session),
            session_length=self.session_length,
            recent_skip_rate=float(skip_rate),
            recent_genres=[s.genre for s in self.current_session[-3:]],
        )

    def get_random_song(self, genre: Optional[str] = None) -> Song:
        pool = self.songs_by_genre[genre] if genre else self.songs
        return pool[int(self.rng.integers(len(pool)))]

    # ── dimension properties ─────────────────────────────────────────────────
    @property
    def num_songs(self) -> int:
        return len(self.songs)

    @property
    def num_genres(self) -> int:
        return len(GENRES)

    @property
    def song_feature_dim(self) -> int:
        return self.songs[0].feature_vector().shape[0]  # 13

    @property
    def context_dim(self) -> int:
        return self._make_context().to_vector().shape[0]  # 8


# ── quick smoke-test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    env = MusicEnvironment(session_length=10, seed=42)
    print(f"Catalog: {env.num_songs} songs | {env.num_genres} genres")
    print(f"Song feature dim: {env.song_feature_dim}  Context dim: {env.context_dim}")

    ctx = env.reset()
    total = 0.0
    for i in range(env.session_length):
        song = env.get_random_song()
        reward, done, ctx, info = env.step(song)
        total += reward
        print(f"  [{i+1:2d}] {song.genre:6s}/{song.mood:11s} "
              f"listen={info['listen_through']:.2f}  reward={reward:+.3f}")
    print(f"\nSession total: {total:.3f}  (random baseline)")
