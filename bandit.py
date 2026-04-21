"""
Contextual Bandit with Thompson Sampling (primary) and UCB1 (alternative).

Arms  = 6 genres
Context bins = time_of_day (4) × session_phase (3) = 12 bins

Thompson Sampling maintains Beta(α, β) posteriors for every (context_bin, genre)
pair and samples from them to balance exploration vs exploitation.
"""

import numpy as np
from typing import List, Tuple, Dict, Optional

from environment import GENRES, SessionContext

TIME_BINS  = ['morning', 'afternoon', 'evening', 'night']
PHASE_BINS = ['early', 'mid', 'late']
N_CONTEXT_BINS = len(TIME_BINS) * len(PHASE_BINS)  # 12


def _context_bin(context: SessionContext) -> int:
    """Maps a SessionContext to a discrete integer bin."""
    time_idx  = TIME_BINS.index(context.time_of_day)
    pos_norm  = context.session_position / max(context.session_length - 1, 1)
    phase_idx = min(int(pos_norm * 3), 2)
    return time_idx * len(PHASE_BINS) + phase_idx


def _reward_to_prob(reward: float) -> float:
    """
    Normalises reward from [-0.5, 1.3] → (0, 1) for Beta posterior updates.
    Uses a linear map: p = (r + 0.5) / 1.8
    """
    return float(np.clip((reward + 0.5) / 1.8, 0.01, 0.99))


class ThompsonSamplingBandit:
    """
    Contextual Thompson Sampling bandit.

    For each of the 12 context bins we keep a Beta(α, β) posterior per genre.
    On each call to select_genre():
      1. Sample θ_i ~ Beta(α_i, β_i) for every genre i.
      2. Pick argmax θ.
    On update(), shift the posterior toward the observed reward.
    """

    def __init__(
        self,
        n_genres:     int   = 6,
        prior_alpha:  float = 1.0,
        prior_beta:   float = 1.0,
        seed:         int   = 42,
    ):
        self.n_genres = n_genres
        self.genres   = GENRES
        self.rng      = np.random.default_rng(seed)

        # Beta posteriors  shape: (n_context_bins, n_genres)
        self.alphas = np.full((N_CONTEXT_BINS, n_genres), prior_alpha, dtype=float)
        self.betas  = np.full((N_CONTEXT_BINS, n_genres), prior_beta,  dtype=float)

        # Metrics bookkeeping
        self.total_pulls:      int        = 0
        self.genre_pull_counts: np.ndarray = np.zeros(n_genres)
        self.exploration_log:  List[bool]  = []  # True = exploratory pull

    # ── core interface ────────────────────────────────────────────────────────
    def select_genre(self, context: SessionContext) -> Tuple[int, str, bool]:
        """
        Sample from posteriors → select genre with highest sample.
        Returns (genre_idx, genre_name, was_exploratory).
        """
        ctx_bin = _context_bin(context)

        # Draw one sample per genre from its Beta posterior
        samples = np.array([
            self.rng.beta(self.alphas[ctx_bin, i], self.betas[ctx_bin, i])
            for i in range(self.n_genres)
        ])
        chosen_idx = int(np.argmax(samples))

        # Determine whether this diverged from the greedy (mean-based) choice
        means      = self.alphas[ctx_bin] / (self.alphas[ctx_bin] + self.betas[ctx_bin])
        greedy_idx = int(np.argmax(means))
        is_exploratory = chosen_idx != greedy_idx

        self.total_pulls += 1
        self.genre_pull_counts[chosen_idx] += 1
        self.exploration_log.append(is_exploratory)

        return chosen_idx, self.genres[chosen_idx], is_exploratory

    def update(self, context: SessionContext, genre_idx: int, reward: float):
        """
        Update Beta posterior for (context_bin, genre_idx) given observed reward.
        Treats normalised reward as a noisy Bernoulli success probability.
        """
        ctx_bin   = _context_bin(context)
        p_success = _reward_to_prob(reward)
        self.alphas[ctx_bin, genre_idx] += p_success
        self.betas[ctx_bin,  genre_idx] += (1.0 - p_success)

    # ── diagnostics ───────────────────────────────────────────────────────────
    def get_genre_means(self) -> Dict[str, float]:
        """Mean posterior reward estimate per genre, averaged across context bins."""
        means     = self.alphas / (self.alphas + self.betas)   # (12, 6)
        avg_means = means.mean(axis=0)                          # (6,)
        return {g: float(avg_means[i]) for i, g in enumerate(self.genres)}

    def get_posterior_std(self) -> Dict[str, float]:
        """Posterior std dev per genre (averaged over context bins)."""
        a, b  = self.alphas, self.betas
        var   = (a * b) / ((a + b) ** 2 * (a + b + 1))
        std   = np.sqrt(var).mean(axis=0)
        return {g: float(std[i]) for i, g in enumerate(self.genres)}

    def exploration_rate(self, window: int = 100) -> float:
        """Fraction of recent genre selections that were exploratory."""
        recent = self.exploration_log[-window:] if len(self.exploration_log) > 0 else []
        return float(np.mean(recent)) if recent else 1.0

    def genre_entropy(self) -> float:
        """Shannon entropy of the genre selection distribution (lower = more certain)."""
        if self.total_pulls == 0:
            return float(np.log(self.n_genres))
        p = self.genre_pull_counts / self.total_pulls
        p = p[p > 0]
        return float(-np.sum(p * np.log(p)))

    def save_state(self, path: str):
        """Persist Beta posterior parameters to JSON."""
        import json
        with open(path, 'w') as f:
            json.dump({'alphas': self.alphas.tolist(), 'betas': self.betas.tolist()}, f)

    def load_state(self, path: str):
        """Restore Beta posterior parameters from JSON."""
        import json
        with open(path) as f:
            s = json.load(f)
        self.alphas = np.array(s['alphas'])
        self.betas  = np.array(s['betas'])


class UCBBandit:
    """
    UCB1 bandit (context-free) for comparison with Thompson Sampling.
    UCB score = mean_reward + c * sqrt(log(t) / n_i)
    """

    def __init__(self, n_genres: int = 6, c: float = 2.0):
        self.n_genres = n_genres
        self.genres   = GENRES
        self.c        = c

        self.counts  = np.zeros(n_genres)
        self.values  = np.zeros(n_genres)
        self.total_pulls    = 0
        self.exploration_log: List[bool] = []

    def select_genre(self, context: SessionContext) -> Tuple[int, str, bool]:
        self.total_pulls += 1

        # Force-explore each arm at least once
        unpulled = np.where(self.counts == 0)[0]
        if len(unpulled) > 0:
            idx = int(unpulled[0])
            self.counts[idx] += 1
            self.exploration_log.append(True)
            return idx, self.genres[idx], True

        ucb_scores = self.values + self.c * np.sqrt(np.log(self.total_pulls) / self.counts)
        idx        = int(np.argmax(ucb_scores))
        greedy_idx = int(np.argmax(self.values))
        is_exp     = idx != greedy_idx

        self.counts[idx] += 1
        self.exploration_log.append(is_exp)
        return idx, self.genres[idx], is_exp

    def update(self, context: SessionContext, genre_idx: int, reward: float):
        n = self.counts[genre_idx]
        self.values[genre_idx] = ((n - 1) * self.values[genre_idx] + reward) / n

    def exploration_rate(self, window: int = 100) -> float:
        recent = self.exploration_log[-window:]
        return float(np.mean(recent)) if recent else 1.0


# ── quick smoke-test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    from environment import MusicEnvironment

    env    = MusicEnvironment(session_length=10, seed=42)
    bandit = ThompsonSamplingBandit(n_genres=6, seed=42)

    print("Thompson Sampling Bandit — 100-session smoke test")
    session_rewards = []

    for ep in range(100):
        ctx          = env.reset()
        sess_reward  = 0.0

        for _ in range(env.session_length):
            ctx = env._make_context()
            genre_idx, genre, _ = bandit.select_genre(ctx)
            song = env.get_random_song(genre)
            reward, done, ctx, _ = env.step(song)
            bandit.update(ctx, genre_idx, reward)
            sess_reward += reward

        session_rewards.append(sess_reward)

    print(f"\nLearned genre means:")
    for g, v in sorted(bandit.get_genre_means().items(), key=lambda x: -x[1]):
        print(f"  {g:8s}: {v:.3f}")
    print(f"\nAvg session reward (last 20): {np.mean(session_rewards[-20:]):.3f}")
    print(f"Exploration rate:            {bandit.exploration_rate():.3f}")
