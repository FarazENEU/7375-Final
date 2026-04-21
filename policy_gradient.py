"""
REINFORCE Policy Gradient agent for session-level playlist sequencing.

State  : encoded session history — recent song features + their rewards + context vector
Action : next genre to recommend (6 discrete choices)
Policy : linear softmax  π(a|s) = softmax(W·s + b)
Update : REINFORCE with running-mean baseline for variance reduction
           θ ← θ + α · Σ_t (G_t − b) · ∇ log π(a_t | s_t)

No PyTorch / TensorFlow required — everything is plain NumPy.
"""

import numpy as np
from typing import List, Tuple, Dict

from environment import GENRES, Song, SessionContext

GAMMA = 0.99   # discount factor for returns


# ── Linear softmax policy ──────────────────────────────────────────────────────
class LinearSoftmaxPolicy:
    """
    π(a|s) = softmax(W @ s + b)
    W ∈ R^(n_actions × state_dim),  b ∈ R^(n_actions,)

    Gradient of log π(a|s) w.r.t. logits = one_hot(a) − π(a|s)
    """

    def __init__(self, state_dim: int, n_actions: int, lr: float = 0.01, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.W        = rng.normal(0.0, 0.01, (n_actions, state_dim))
        self.b        = np.zeros(n_actions)
        self.lr       = lr
        self.n_actions = n_actions

    def probs(self, state: np.ndarray) -> np.ndarray:
        logits = self.W @ state + self.b
        logits -= logits.max()          # numerical stability before exp
        e = np.exp(logits)
        return e / e.sum()

    def select_action(self, state: np.ndarray, greedy: bool = False) -> int:
        p = self.probs(state)
        return int(np.argmax(p)) if greedy else int(np.random.choice(self.n_actions, p=p))

    def update(
        self,
        states:   List[np.ndarray],
        actions:  List[int],
        returns:  List[float],
    ):
        """
        REINFORCE parameter update.
        Vectorised over the episode: accumulates gradient for each (s_t, a_t, G_t).
        """
        for state, action, G in zip(states, actions, returns):
            p             = self.probs(state)
            grad_logits   = -p.copy()
            grad_logits[action] += 1.0          # ∇ log π = e_a − π
            self.W += self.lr * G * np.outer(grad_logits, state)
            self.b += self.lr * G * grad_logits


# ── REINFORCE agent ────────────────────────────────────────────────────────────
class REINFORCEAgent:
    """
    Session-level REINFORCE agent.

    At each step it encodes the session history into a state vector, then samples
    a genre from its policy.  At the end of the session, it computes discounted
    returns and runs one gradient update.
    """

    def __init__(
        self,
        song_feature_dim: int   = 13,
        context_dim:      int   = 8,
        n_genres:         int   = 6,
        history_len:      int   = 3,   # how many past songs to encode in state
        lr:               float = 0.01,
        baseline_decay:   float = 0.99,
        seed:             int   = 42,
    ):
        self.n_genres      = n_genres
        self.history_len   = history_len
        self.genres        = GENRES
        self.song_feat_dim = song_feature_dim

        # state = recent song features (H × F) + recent rewards (H,) + context (C,)
        self.state_dim = history_len * song_feature_dim + history_len + context_dim

        self.policy  = LinearSoftmaxPolicy(self.state_dim, n_genres, lr=lr, seed=seed)

        # Exponentially moving average baseline (reduces gradient variance)
        self.baseline       = 0.0
        self.baseline_decay = baseline_decay

        # Per-episode buffers (cleared after each update)
        self._states:  List[np.ndarray] = []
        self._actions: List[int]        = []
        self._rewards: List[float]      = []

        # Logged metrics
        self.episode_returns: List[float] = []
        self.policy_entropy:  List[float] = []  # per-step entropy

    # ── state encoding ────────────────────────────────────────────────────────
    def encode_state(
        self,
        recent_songs:   List[Song],
        recent_rewards: List[float],
        context:        SessionContext,
    ) -> np.ndarray:
        """
        Builds a fixed-size (state_dim,) vector from the rolling session window.
        Older steps outside the history window are zero-padded.
        """
        hist_feats   = np.zeros(self.history_len * self.song_feat_dim)
        hist_rewards = np.zeros(self.history_len)

        window_songs   = recent_songs[-self.history_len:]
        window_rewards = recent_rewards[-self.history_len:]

        for i, (song, rew) in enumerate(zip(window_songs, window_rewards)):
            start = i * self.song_feat_dim
            hist_feats[start: start + self.song_feat_dim] = song.feature_vector()
            hist_rewards[i] = rew

        return np.concatenate([hist_feats, hist_rewards, context.to_vector()])

    # ── action selection ──────────────────────────────────────────────────────
    def select_genre(
        self,
        recent_songs:   List[Song],
        recent_rewards: List[float],
        context:        SessionContext,
        greedy:         bool = False,
    ) -> Tuple[int, str, np.ndarray]:
        """
        Encodes the current state, samples a genre from the policy.
        Returns (genre_idx, genre_name, state_vector).
        """
        state  = self.encode_state(recent_songs, recent_rewards, context)
        action = self.policy.select_action(state, greedy=greedy)

        # Track entropy for visualisation
        p       = self.policy.probs(state)
        entropy = float(-np.sum(p * np.log(p + 1e-8)))
        self.policy_entropy.append(entropy)

        return action, self.genres[action], state

    # ── episode recording & update ────────────────────────────────────────────
    def record_step(self, state: np.ndarray, action: int, reward: float):
        """Buffer one (s, a, r) transition."""
        self._states.append(state)
        self._actions.append(action)
        self._rewards.append(reward)

    def finish_episode(self) -> float:
        """
        Compute discounted returns, subtract baseline, update policy.
        Clears the episode buffer.  Returns the undiscounted episode return.
        """
        if not self._rewards:
            return 0.0

        T = len(self._rewards)

        # G_t = r_t + γ·r_{t+1} + γ²·r_{t+2} + …
        returns = np.zeros(T)
        G = 0.0
        for t in reversed(range(T)):
            G         = self._rewards[t] + GAMMA * G
            returns[t] = G

        ep_return = float(returns[0])

        # Update EMA baseline
        self.baseline = self.baseline_decay * self.baseline + (1 - self.baseline_decay) * float(np.mean(returns))

        # Advantage = return − baseline
        advantages = (returns - self.baseline).tolist()

        # REINFORCE gradient step
        self.policy.update(self._states, self._actions, advantages)

        self.episode_returns.append(ep_return)

        # Clear buffers
        self._states  = []
        self._actions = []
        self._rewards = []

        return ep_return

    # ── persistence ──────────────────────────────────────────────────────────
    def save_weights(self, path: str):
        """Pickle policy weight matrices to disk (no PyTorch required)."""
        import pickle
        with open(path, 'wb') as f:
            pickle.dump({'W': self.policy.W.copy(), 'b': self.policy.b.copy()}, f)

    def load_weights(self, path: str):
        """Restore policy weight matrices from disk."""
        import pickle
        with open(path, 'rb') as f:
            w = pickle.load(f)
        self.policy.W = w['W']
        self.policy.b = w['b']

    # ── diagnostics ───────────────────────────────────────────────────────────
    def get_genre_probs(self, context: SessionContext) -> Dict[str, float]:
        """
        Returns the policy's genre distribution for a zero-history state
        (used to visualise what the agent prefers at this point in training).
        """
        state = np.zeros(self.state_dim)
        state[-context.context_dim:] = context.to_vector()
        p = self.policy.probs(state)
        return {g: float(p[i]) for i, g in enumerate(self.genres)}

    def recent_entropy(self, window: int = 50) -> float:
        """Mean policy entropy over recent steps."""
        recent = self.policy_entropy[-window:] if self.policy_entropy else [float(np.log(self.n_genres))]
        return float(np.mean(recent))


# ── quick smoke-test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    from environment import MusicEnvironment

    env   = MusicEnvironment(session_length=10, seed=42)
    agent = REINFORCEAgent(
        song_feature_dim=env.song_feature_dim,
        context_dim=env.context_dim,
        n_genres=env.num_genres,
        history_len=3,
        lr=0.01,
        seed=42,
    )

    print("REINFORCE Agent — 100-session smoke test")

    for ep in range(100):
        ctx = env.reset()
        for _ in range(env.session_length):
            ctx = env._make_context()
            g_idx, genre, state = agent.select_genre(env.current_session, env.current_rewards, ctx)
            song = env.get_random_song(genre)
            reward, done, ctx, _ = env.step(song)
            agent.record_step(state, g_idx, reward)
        ep_return = agent.finish_episode()

        if ep % 20 == 0:
            print(f"  Ep {ep:3d}: return={ep_return:.3f}  baseline={agent.baseline:.3f}  "
                  f"entropy={agent.recent_entropy():.3f}")

    print("\nLearned genre probs (neutral state, evening):")
    ctx = env._make_context()
    for g, p in sorted(agent.get_genre_probs(ctx).items(), key=lambda x: -x[1]):
        print(f"  {g:8s}: {p:.3f}")
