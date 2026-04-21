"""
Ablation study: compares three training configurations on the same axes.

  1. Bandit only   — Thompson Sampling picks genre; no PG, random sequencing
  2. PG only       — REINFORCE picks genre; no bandit, uniform random genre selection
  3. Combined      — full system (existing orchestrator behaviour)

Plots cumulative reward and genre hit rate for all 3.
Saves: ablation_results.png
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import MaxNLocator

from environment import MusicEnvironment, GENRES, PREFERRED_GENRES
from bandit import ThompsonSamplingBandit
from policy_gradient import REINFORCEAgent
from orchestrator import MusicRecommendationOrchestrator

NUM_EPISODES   = 1000
SESSION_LENGTH = 10
SEED           = 42
WINDOW         = 50

COLORS = {
    'bandit_only': '#1565C0',
    'pg_only':     '#2E7D32',
    'combined':    '#C62828',
}


def rolling_mean(arr: np.ndarray, w: int) -> np.ndarray:
    out = np.empty_like(arr, dtype=float)
    for i in range(len(arr)):
        out[i] = arr[max(0, i - w + 1): i + 1].mean()
    return out


# ── Configuration 1: Bandit only ─────────────────────────────────────────────
def run_bandit_only(num_episodes: int, seed: int) -> dict:
    """Genre selected by Thompson Sampling; no PG updates, no session-level learning."""
    env    = MusicEnvironment(session_length=SESSION_LENGTH, seed=seed)
    bandit = ThompsonSamplingBandit(n_genres=env.num_genres, seed=seed)

    session_rewards, hit_rates = [], []

    for _ in range(num_episodes):
        env.reset()
        step_rewards, hits = [], []

        for _ in range(SESSION_LENGTH):
            ctx = env._make_context()
            genre_idx, genre, _ = bandit.select_genre(ctx)
            song = env.get_random_song(genre)
            reward, _, _, _ = env.step(song)
            bandit.update(ctx, genre_idx, reward)
            step_rewards.append(reward)
            hits.append(genre in PREFERRED_GENRES)

        session_rewards.append(float(np.sum(step_rewards)))
        hit_rates.append(float(np.mean(hits)))

    return {'session_rewards': session_rewards, 'hit_rates': hit_rates}


# ── Configuration 2: PG only ──────────────────────────────────────────────────
def run_pg_only(num_episodes: int, seed: int) -> dict:
    """Genre selected by REINFORCE policy; no bandit (uniform random genre fallback)."""
    env   = MusicEnvironment(session_length=SESSION_LENGTH, seed=seed)
    agent = REINFORCEAgent(
        song_feature_dim=env.song_feature_dim,
        context_dim=env.context_dim,
        n_genres=env.num_genres,
        history_len=3,
        lr=0.01,
        seed=seed,
    )

    session_rewards, hit_rates = [], []

    for _ in range(num_episodes):
        env.reset()
        step_rewards, hits = [], []

        for _ in range(SESSION_LENGTH):
            ctx = env._make_context()
            genre_idx, genre, state = agent.select_genre(
                env.current_session, env.current_rewards, ctx
            )
            song = env.get_random_song(genre)
            reward, _, _, _ = env.step(song)
            agent.record_step(state, genre_idx, reward)
            step_rewards.append(reward)
            hits.append(genre in PREFERRED_GENRES)

        agent.finish_episode()
        session_rewards.append(float(np.sum(step_rewards)))
        hit_rates.append(float(np.mean(hits)))

    return {'session_rewards': session_rewards, 'hit_rates': hit_rates}


# ── Configuration 3: Combined (full system) ───────────────────────────────────
def run_combined(num_episodes: int, seed: int) -> dict:
    env  = MusicEnvironment(session_length=SESSION_LENGTH, seed=seed)
    orch = MusicRecommendationOrchestrator(env, lr=0.01, seed=seed)

    session_rewards, hit_rates = [], []
    for _ in range(num_episodes):
        m = orch.run_session()
        session_rewards.append(m['total_reward'])
        hit_rates.append(m['genre_hit_rate'])

    return {'session_rewards': session_rewards, 'hit_rates': hit_rates}


# ── Plotting ──────────────────────────────────────────────────────────────────
def plot_ablation(results: dict, save_path: str = 'ablation_results.png'):
    episodes = np.arange(1, NUM_EPISODES + 1)

    fig = plt.figure(figsize=(14, 5))
    fig.suptitle('Ablation Study — Bandit Only vs PG Only vs Combined',
                 fontsize=13, fontweight='bold')
    gs = gridspec.GridSpec(1, 2, figure=fig, wspace=0.32)

    labels = {
        'bandit_only': 'Bandit only (Thompson Sampling)',
        'pg_only':     'PG only (REINFORCE)',
        'combined':    'Combined (full system)',
    }

    # ── Cumulative reward ─────────────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 0])
    for key, data in results.items():
        cum = np.cumsum(data['session_rewards'])
        ax.plot(episodes, cum, color=COLORS[key], linewidth=1.8, label=labels[key])
    ax.set_title('Cumulative Reward', fontweight='bold')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Cumulative Reward')
    ax.legend(fontsize=8)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.grid(True, alpha=0.25)

    # ── Genre hit rate (rolling) ──────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 1])
    ax.axhline(y=0.5, color='#9E9E9E', linestyle='--', linewidth=1.0,
               label='random baseline (0.50)', zorder=1)
    for key, data in results.items():
        smooth = rolling_mean(np.array(data['hit_rates']), WINDOW)
        ax.plot(episodes, smooth, color=COLORS[key], linewidth=1.8,
                label=labels[key], zorder=2)
    ax.set_title(f'Genre Hit Rate (rolling avg w={WINDOW})', fontweight='bold')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Fraction of Preferred Genres')
    ax.set_ylim(0.3, 1.05)
    ax.legend(fontsize=8)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f'Saved: {save_path}')
    plt.close(fig)


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    configs = {
        'bandit_only': run_bandit_only,
        'pg_only':     run_pg_only,
        'combined':    run_combined,
    }
    results = {}
    for name, fn in configs.items():
        print(f'Running {name}...')
        results[name] = fn(NUM_EPISODES, SEED)
        final_hit = float(np.mean(results[name]['hit_rates'][-100:]))
        final_rew = float(np.mean(results[name]['session_rewards'][-100:]))
        print(f'  avg reward (last 100): {final_rew:+.3f}  hit rate: {final_hit:.3f}')

    plot_ablation(results)
    print('\nDone. Open ablation_results.png to view.')
