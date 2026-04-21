"""
Visualise learning curves from a completed training run.

Usage:
    python visualize.py                       # reads metrics.json, saves PNG files
    python visualize.py --input metrics.json  # explicit path

Outputs:
    learning_curves.png  — 4-panel core learning curves
    genre_analysis.png   — bandit belief convergence + genre selection distribution
"""

import argparse
import json
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import MaxNLocator

PREFERRED_GENRES = ['jazz', 'lo-fi', 'indie']
ALL_GENRES       = ['jazz', 'lo-fi', 'indie', 'pop', 'rock', 'edm']
GENRE_COLORS     = {
    'jazz':  '#2196F3',
    'lo-fi': '#9C27B0',
    'indie': '#4CAF50',
    'pop':   '#FF9800',
    'rock':  '#F44336',
    'edm':   '#607D8B',
}


def rolling_mean(arr: np.ndarray, window: int) -> np.ndarray:
    result = np.empty_like(arr, dtype=float)
    for i in range(len(arr)):
        start     = max(0, i - window + 1)
        result[i] = arr[start: i + 1].mean()
    return result


def load(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


# ── Plot 1: Core learning curves (2×2 grid) ───────────────────────────────────
def plot_learning_curves(data: dict, save_path: str = "learning_curves.png", window: int = 50):
    logs     = data["logs"]
    episodes = np.array(logs["episode"])
    n        = len(episodes)

    fig = plt.figure(figsize=(14, 10))
    fig.suptitle(
        "Music Recommendation RL Agent — Learning Curves",
        fontsize=15, fontweight='bold', y=0.98,
    )
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.35)

    # ── 1. Cumulative Reward ──────────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 0])
    cum = np.array(logs["cumulative_reward"])
    ax.plot(episodes, cum, color='#1565C0', linewidth=1.5)
    ax.fill_between(episodes, 0, cum, alpha=0.08, color='#1565C0')
    ax.set_title("Cumulative Reward", fontweight='bold')
    ax.set_xlabel("Episode")
    ax.set_ylabel("Cumulative Reward")
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.grid(True, alpha=0.25)

    # ── 2. Rolling Average Session Reward + confidence band ──────────────────
    ax = fig.add_subplot(gs[0, 1])
    raw    = np.array(logs["total_reward"])
    smooth = rolling_mean(raw, window)
    # rolling std for ±1σ band — same window, aligned with smooth
    rolling_std = np.array([
        np.std(raw[max(0, i - window): i + 1]) for i in range(len(raw))
    ])
    ax.plot(episodes, raw,    color='#EF9A9A', alpha=0.35, linewidth=0.7, label='raw')
    ax.plot(episodes, smooth, color='#C62828', linewidth=2.0, label=f'rolling avg (w={window})')
    ax.fill_between(
        episodes,
        smooth - rolling_std,
        smooth + rolling_std,
        alpha=0.20, color='#C62828', label='±1 std',
    )
    ax.set_title("Session Reward (Rolling Avg ± 1σ)", fontweight='bold')
    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward / Session")
    ax.legend(fontsize=8, loc='lower right')
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.grid(True, alpha=0.25)

    # ── 3. Genre Hit Rate ─────────────────────────────────────────────────────
    ax = fig.add_subplot(gs[1, 0])
    hit_raw    = np.array(logs["genre_hit_rate"])
    hit_smooth = rolling_mean(hit_raw, window)
    # Theoretical chance baseline: 3 preferred out of 6 genres → 0.50
    chance = 3 / 6
    ax.axhline(y=chance, color='#9E9E9E', linestyle='--', linewidth=1.2,
               label=f'random baseline ({chance:.2f})', zorder=1)
    ax.plot(episodes, hit_raw,    color='#A5D6A7', alpha=0.45, linewidth=0.7, label='raw')
    ax.plot(episodes, hit_smooth, color='#2E7D32', linewidth=2.0,
            label=f'rolling avg (w={window})', zorder=2)
    ax.set_title("Genre Hit Rate  (preferred: jazz / lo-fi / indie)", fontweight='bold')
    ax.set_xlabel("Episode")
    ax.set_ylabel("Fraction of Preferred Genres")
    ax.set_ylim(0.0, 1.05)
    ax.legend(fontsize=8, loc='lower right')
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.grid(True, alpha=0.25)

    # ── 4. Exploration Rate ───────────────────────────────────────────────────
    ax = fig.add_subplot(gs[1, 1])
    explore    = np.array(logs["exploration_rate"])
    exp_smooth = rolling_mean(explore, window)
    ax.plot(episodes, explore,    color='#FFCC80', alpha=0.45, linewidth=0.7, label='raw')
    ax.plot(episodes, exp_smooth, color='#E65100', linewidth=2.0, label=f'rolling avg (w={window})')
    ax.set_title("Thompson Sampling Exploration Rate", fontweight='bold')
    ax.set_xlabel("Episode")
    ax.set_ylabel("Fraction Exploratory Pulls")
    ax.set_ylim(0.0, 1.05)
    ax.legend(fontsize=8, loc='upper right')
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.grid(True, alpha=0.25)

    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close(fig)


# ── Plot 2: Genre-level analysis (1×2 grid) ───────────────────────────────────
def plot_genre_analysis(data: dict, save_path: str = "genre_analysis.png", window: int = 50):
    logs        = data["logs"]
    genre_logs  = data.get("genre_logs", {})
    snapshots   = data.get("bandit_snapshots", [])
    episodes    = np.array(logs["episode"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Genre Analysis", fontsize=14, fontweight='bold')

    # ── 2a. Bandit belief convergence (snapshot means) ───────────────────────
    ax = axes[0]
    if snapshots:
        snap_eps = np.array([s["episode"] for s in snapshots])
        for g in ALL_GENRES:
            vals = np.array([s["means"].get(g, 0.5) for s in snapshots])
            ax.plot(snap_eps, vals, color=GENRE_COLORS[g], linewidth=2.0,
                    marker='o', markersize=4, label=g)
        ax.set_title("Bandit Genre Mean Estimates over Time", fontweight='bold')
        ax.set_xlabel("Episode (snapshot)")
        ax.set_ylabel("Mean Reward Estimate")
        ax.set_ylim(0.4, 0.9)
        ax.legend(fontsize=8, ncol=2)
        ax.grid(True, alpha=0.25)
    else:
        ax.text(0.5, 0.5, "No snapshots available", ha='center', va='center', transform=ax.transAxes)

    # ── 2b. Genre selection share (rolling) ──────────────────────────────────
    ax = axes[1]
    if genre_logs:
        total_per_ep = np.array([
            sum(genre_logs[g][i] for g in ALL_GENRES)
            for i in range(len(episodes))
        ], dtype=float)
        total_per_ep = np.where(total_per_ep == 0, 1, total_per_ep)  # avoid /0

        for g in ALL_GENRES:
            raw_share = np.array(genre_logs[g], dtype=float) / total_per_ep
            smooth    = rolling_mean(raw_share, window)
            lw        = 2.2 if g in PREFERRED_GENRES else 1.2
            ls        = '-'  if g in PREFERRED_GENRES else '--'
            ax.plot(episodes, smooth, color=GENRE_COLORS[g], linewidth=lw,
                    linestyle=ls, label=g)

        ax.axhline(y=1/6, color='#9E9E9E', linestyle=':', linewidth=1.0, label='uniform (1/6)')
        ax.set_title(f"Genre Selection Share (rolling avg w={window})\n"
                     f"Solid = preferred, dashed = others", fontweight='bold')
        ax.set_xlabel("Episode")
        ax.set_ylabel("Share of Recommendations")
        ax.set_ylim(0.0, 0.55)
        ax.legend(fontsize=8, ncol=2)
        ax.grid(True, alpha=0.25)
    else:
        ax.text(0.5, 0.5, "No genre_logs available", ha='center', va='center', transform=ax.transAxes)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close(fig)


# ── Plot 3: PG entropy (policy confidence) ────────────────────────────────────
def plot_pg_entropy(data: dict, save_path: str = "pg_entropy.png", window: int = 50):
    logs     = data["logs"]
    episodes = np.array(logs["episode"])
    entropy  = np.array(logs.get("pg_entropy", []))

    if len(entropy) == 0:
        print("No pg_entropy data; skipping entropy plot.")
        return

    fig, ax = plt.subplots(figsize=(8, 4))
    smooth  = rolling_mean(entropy, window)
    max_ent = float(np.log(6))  # uniform distribution over 6 genres

    ax.axhline(y=max_ent, color='#9E9E9E', linestyle='--', linewidth=1.2, label=f'max entropy ({max_ent:.2f})')
    ax.plot(episodes, entropy, color='#CE93D8', alpha=0.35, linewidth=0.7, label='raw')
    ax.plot(episodes, smooth,  color='#6A1B9A', linewidth=2.0, label=f'rolling avg (w={window})')
    ax.set_title("Policy Gradient Entropy (lower = more confident genre preference)",
                 fontweight='bold')
    ax.set_xlabel("Episode")
    ax.set_ylabel("Policy Entropy (nats)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close(fig)


# ── CLI entry-point ───────────────────────────────────────────────────────────
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Visualise music RL agent learning curves")
    p.add_argument("--input",  type=str, default="metrics.json", help="metrics JSON from train.py")
    p.add_argument("--window", type=int, default=50, help="rolling average window")
    return p


if __name__ == "__main__":
    args = build_arg_parser().parse_args()

    if not os.path.exists(args.input):
        print(f"ERROR: '{args.input}' not found.  Run  python train.py  first.")
        raise SystemExit(1)

    data = load(args.input)
    n    = len(data["logs"]["episode"])
    print(f"Loaded {n} episodes from {args.input}")

    plot_learning_curves(data, save_path="learning_curves.png", window=args.window)
    plot_genre_analysis(data,  save_path="genre_analysis.png",  window=args.window)
    plot_pg_entropy(data,      save_path="pg_entropy.png",      window=args.window)

    print("\nAll plots saved.  Open the PNG files to view learning curves.")
