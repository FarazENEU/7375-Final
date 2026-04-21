"""
Orchestrator — hierarchical recommendation agent.

Decision flow for each song slot in a session:
  1. Policy Gradient (REINFORCE) proposes a genre based on session history.
  2. Thompson Sampling Bandit proposes a genre based on context posteriors.
  3. The orchestrator blends the two signals:
       • Early training  → trust the bandit (fast contextual learning)
       • Later training  → trust the PG more (learns sequence patterns)
  4. A random song is drawn from the chosen genre and played.
  5. Reward is fed back to BOTH agents.

The split is controlled by pg_ramp_episodes: the weight on PG grows linearly
from 0 → max_pg_weight over that many episodes.
"""

import numpy as np
from typing import List, Dict, Tuple

from environment import MusicEnvironment, Song, SessionContext, PREFERRED_GENRES
from bandit import ThompsonSamplingBandit
from policy_gradient import REINFORCEAgent


class MusicRecommendationOrchestrator:
    """
    Combines Thompson Sampling (exploration/exploitation per context) and
    REINFORCE (session-level sequence learning) into a single agent.
    """

    def __init__(
        self,
        env:               MusicEnvironment,
        lr:                float = 0.01,
        max_pg_weight:     float = 0.70,  # maximum influence of PG once warmed up
        pg_ramp_episodes:  int   = 300,   # episodes to ramp PG weight from 0 → max
        seed:              int   = 42,
    ):
        self.env              = env
        self.max_pg_weight    = max_pg_weight
        self.pg_ramp_episodes = pg_ramp_episodes

        self.bandit   = ThompsonSamplingBandit(n_genres=env.num_genres, seed=seed)
        self.pg_agent = REINFORCEAgent(
            song_feature_dim=env.song_feature_dim,
            context_dim=env.context_dim,
            n_genres=env.num_genres,
            history_len=3,
            lr=lr,
            seed=seed,
        )

        self.episode = 0

        # Accumulated metrics for the whole run
        self.all_session_rewards: List[float] = []
        self.all_step_rewards:    List[float] = []
        self.genre_hit_rates:     List[float] = []  # fraction of preferred genres per session
        self.genre_selections:    List[Dict[str, int]] = []  # genre counts per session

    # ── per-step selection ────────────────────────────────────────────────────
    def select_song(self, context: SessionContext) -> Tuple[Song, int, str, Dict]:
        """
        Chooses the next song to recommend.
        Returns (song, genre_idx, genre_name, info_dict).
        """
        # --- policy gradient proposal ---
        pg_idx, pg_genre, state = self.pg_agent.select_genre(
            self.env.current_session,
            self.env.current_rewards,
            context,
        )

        # --- bandit proposal ---
        bandit_idx, bandit_genre, is_exploratory = self.bandit.select_genre(context)

        # --- blend: PG weight grows linearly until pg_ramp_episodes ---
        pg_weight  = min(self.max_pg_weight, self.episode / max(self.pg_ramp_episodes, 1))
        use_pg     = self.env.rng.random() < pg_weight

        if use_pg:
            final_idx, final_genre, mode = pg_idx, pg_genre, 'pg'
        else:
            final_idx, final_genre, mode = bandit_idx, bandit_genre, 'bandit'

        song = self.env.get_random_song(final_genre)

        return song, final_idx, final_genre, {
            'pg_genre':      pg_genre,
            'bandit_genre':  bandit_genre,
            'final_genre':   final_genre,
            'mode':          mode,
            'is_exploratory': is_exploratory,
            'state':         state,   # PG state vector (used to record transition)
            'pg_weight':     pg_weight,
        }

    # ── full session ──────────────────────────────────────────────────────────
    def run_session(self) -> Dict:
        """
        Runs one complete session (env.session_length steps).
        Updates both agents.  Returns a metrics dict.
        """
        self.env.reset()
        self.episode += 1

        step_rewards:  List[float] = []
        step_genres:   List[str]   = []
        genre_hits:    List[bool]  = []
        genre_counts:  Dict[str, int] = {g: 0 for g in self.env.songs_by_genre}

        for _ in range(self.env.session_length):
            context = self.env._make_context()
            song, genre_idx, genre, info = self.select_song(context)

            reward, done, _, step_info = self.env.step(song)

            # Feed reward back to both agents
            self.bandit.update(context, genre_idx, reward)
            self.pg_agent.record_step(info['state'], genre_idx, reward)

            step_rewards.append(reward)
            step_genres.append(genre)
            genre_hits.append(genre in PREFERRED_GENRES)
            genre_counts[genre] = genre_counts.get(genre, 0) + 1

        # End-of-session PG update
        pg_return = self.pg_agent.finish_episode()

        session_total    = float(np.sum(step_rewards))
        genre_hit_rate   = float(np.mean(genre_hits))
        explore_rate     = self.bandit.exploration_rate(window=50)

        self.all_session_rewards.append(session_total)
        self.all_step_rewards.extend(step_rewards)
        self.genre_hit_rates.append(genre_hit_rate)
        self.genre_selections.append(genre_counts)

        return {
            'episode':         self.episode,
            'total_reward':    session_total,
            'mean_reward':     float(np.mean(step_rewards)),
            'pg_return':       pg_return,
            'genre_hit_rate':  genre_hit_rate,
            'exploration_rate': explore_rate,
            'genres':          step_genres,
        }

    # ── aggregate diagnostics ─────────────────────────────────────────────────
    def get_metrics(self, window: int = 50) -> Dict:
        n = len(self.all_session_rewards)
        if n == 0:
            return {}
        w = min(window, n)
        return {
            'episodes':           n,
            'cumulative_reward':  float(np.sum(self.all_session_rewards)),
            'avg_session_reward': float(np.mean(self.all_session_rewards[-w:])),
            'avg_genre_hit_rate': float(np.mean(self.genre_hit_rates[-w:])),
            'exploration_rate':   self.bandit.exploration_rate(window=window),
            'bandit_genre_means': self.bandit.get_genre_means(),
            'pg_entropy':         self.pg_agent.recent_entropy(window=window * self.env.session_length),
        }


# ── quick smoke-test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    env  = MusicEnvironment(session_length=10, seed=42)
    orch = MusicRecommendationOrchestrator(env, lr=0.01, seed=42)

    print("Orchestrator — 50-session smoke test")
    for ep in range(50):
        m = orch.run_session()
        if ep % 10 == 0 or ep == 49:
            print(f"  Ep {ep+1:3d}: reward={m['total_reward']:+.2f}  "
                  f"hit={m['genre_hit_rate']:.2f}  explore={m['exploration_rate']:.2f}")

    print(f"\nFinal metrics: {orch.get_metrics()}")
