"""
Training script — runs the full simulation and saves metrics to metrics.json.

Usage:
    python train.py                   # 1000 episodes, default settings
    python train.py --episodes 500    # fewer episodes for quick testing
    python train.py --seed 7          # different random seed
"""

import argparse
import json
import time
import numpy as np

from environment import MusicEnvironment, GENRES
from orchestrator import MusicRecommendationOrchestrator

LOG_INTERVAL    = 50    # print progress every N episodes
SESSION_LENGTH  = 10    # songs per session


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train the Music Recommendation RL Agent")
    p.add_argument("--episodes", type=int,   default=1000,  help="number of sessions to simulate")
    p.add_argument("--seed",     type=int,   default=42,    help="random seed")
    p.add_argument("--lr",       type=float, default=0.01,  help="REINFORCE learning rate")
    p.add_argument("--out",      type=str,   default="metrics.json", help="output file for metrics")
    return p


def train(num_episodes: int = 1000, seed: int = 42, lr: float = 0.01, out: str = "metrics.json"):
    print("=" * 64)
    print("  Music Recommendation RL Agent — Training")
    print(f"  Episodes: {num_episodes}  |  Session length: {SESSION_LENGTH}  |  Seed: {seed}")
    print("=" * 64)

    env  = MusicEnvironment(session_length=SESSION_LENGTH, seed=seed)
    orch = MusicRecommendationOrchestrator(env, lr=lr, seed=seed)

    # Metric logs (one entry per episode)
    logs: dict = {
        "episode":          [],
        "total_reward":     [],
        "mean_reward":      [],
        "pg_return":        [],
        "genre_hit_rate":   [],
        "exploration_rate": [],
        "cumulative_reward": [],
        "pg_entropy":       [],
    }
    # Per-genre selection counts (for genre analysis plot)
    genre_logs: dict = {g: [] for g in GENRES}

    # Bandit mean snapshots at LOG_INTERVAL
    bandit_snapshots: list = []

    cumulative_reward = 0.0
    start_time        = time.time()

    for ep in range(1, num_episodes + 1):
        m               = orch.run_session()
        cumulative_reward += m['total_reward']

        logs["episode"].append(ep)
        logs["total_reward"].append(m['total_reward'])
        logs["mean_reward"].append(m['mean_reward'])
        logs["pg_return"].append(m['pg_return'])
        logs["genre_hit_rate"].append(m['genre_hit_rate'])
        logs["exploration_rate"].append(m['exploration_rate'])
        logs["cumulative_reward"].append(cumulative_reward)
        logs["pg_entropy"].append(orch.pg_agent.recent_entropy(window=SESSION_LENGTH))

        for g in GENRES:
            genre_logs[g].append(m['genres'].count(g))

        if ep % LOG_INTERVAL == 0:
            window    = min(LOG_INTERVAL, ep)
            avg_r     = float(np.mean(logs["total_reward"][-window:]))
            avg_hit   = float(np.mean(logs["genre_hit_rate"][-window:]))
            elapsed   = time.time() - start_time
            print(f"  Ep {ep:5d}/{num_episodes} | "
                  f"avg_reward={avg_r:+.3f} | "
                  f"hit_rate={avg_hit:.3f} | "
                  f"explore={m['exploration_rate']:.3f} | "
                  f"{elapsed:5.1f}s")

            # Snapshot bandit beliefs
            bandit_snapshots.append({
                "episode": ep,
                "means":   orch.bandit.get_genre_means(),
            })

    elapsed = time.time() - start_time
    print(f"\nTraining complete in {elapsed:.1f}s")

    # ── save metrics ──────────────────────────────────────────────────────────
    output = {
        "config": {
            "num_episodes":  num_episodes,
            "session_length": SESSION_LENGTH,
            "seed":          seed,
            "lr":            lr,
        },
        "logs":             logs,
        "genre_logs":       genre_logs,
        "bandit_snapshots": bandit_snapshots,
        "final_bandit_means": orch.bandit.get_genre_means(),
    }

    with open(out, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Metrics saved → {out}")

    # ── save trained model weights for the CrewAI demo ────────────────────────
    orch.pg_agent.save_weights('policy_weights.pt')
    print("Policy weights saved → policy_weights.pt")

    orch.bandit.save_state('bandit_state.json')
    print("Bandit state saved  → bandit_state.json")

    # ── final summary ─────────────────────────────────────────────────────────
    window = min(100, num_episodes)
    print(f"\nFinal {window}-episode averages:")
    print(f"  Session reward : {np.mean(logs['total_reward'][-window:]):+.3f}")
    print(f"  Genre hit rate : {np.mean(logs['genre_hit_rate'][-window:]):.3f}")
    print(f"  Explore rate   : {np.mean(logs['exploration_rate'][-window:]):.3f}")

    print("\nBandit learned genre means (sorted):")
    for g, v in sorted(orch.bandit.get_genre_means().items(), key=lambda x: -x[1]):
        bar = "█" * int(v * 20)
        print(f"  {g:8s} {v:.3f}  {bar}")

    return logs, orch


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    train(
        num_episodes=args.episodes,
        seed=args.seed,
        lr=args.lr,
        out=args.out,
    )
    print("\nRun  python visualize.py  to generate learning-curve plots.")
