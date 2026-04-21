# Music Recommendation RL Agent

**INFO 7375 — Prompt Engineering & AI — Final Project**

A simulated music recommendation system that learns a user's hidden genre preferences through reinforcement learning, combining two complementary approaches: **Contextual Bandits** (Thompson Sampling) for per-song exploration/exploitation and **REINFORCE Policy Gradient** for session-level sequencing.

---

## Architecture

```
┌──────────────────────────────────────────────────────┐
│                    Orchestrator                       │
│                                                      │
│  ┌─────────────────────┐  ┌────────────────────────┐ │
│  │  Thompson Sampling  │  │  REINFORCE Policy      │ │
│  │  Bandit             │  │  Gradient              │ │
│  │                     │  │                        │ │
│  │  Arms:  6 genres    │  │  State: session history│ │
│  │  Context: 12 bins   │  │  Action: genre choice  │ │
│  │  (time × phase)     │  │  Update: end-of-session│ │
│  └────────┬────────────┘  └──────────┬─────────────┘ │
│           │  blend (bandit → PG over time)            │
│           └─────────────┬────────────┘               │
│                         ▼                            │
│              Select genre → draw song                │
└──────────────────┬───────────────────────────────────┘
                   │
                   ▼
        ┌──────────────────┐
        │ MusicEnvironment │  (simulated user, 60-song catalog)
        └──────────────────┘
```

### Agent 1 — Contextual Thompson Sampling Bandit (`bandit.py`)

- **Arms:** 6 music genres (jazz, lo-fi, indie, pop, rock, edm)
- **Context bins:** 12 = 4 time-of-day × 3 session-phase buckets
- **Posteriors:** Beta(α, β) per (context_bin, genre) pair — updated with each observed reward
- **Exploration:** samples from posteriors; deviating from the greedy mean = exploratory pull
- Naturally balances exploration early (wide Beta) and exploitation later (concentrated Beta)

### Agent 2 — REINFORCE Policy Gradient (`policy_gradient.py`)

- **State:** rolling window of last 3 song feature vectors (13-dim each) + their rewards + 8-dim context = 50-dim state
- **Policy:** linear softmax π(a|s) = softmax(W·s + b), learned with pure NumPy
- **Update:** REINFORCE with EMA baseline for variance reduction
  - G_t = Σ γ^k · r_{t+k}  (γ = 0.99)
  - θ ← θ + α · (G_t − baseline) · ∇ log π(a_t | s_t)
- Learns *sequence* structure: e.g. "after jazz, recommend lo-fi"

### Orchestrator (`orchestrator.py`)

Blends both agents with a linear ramp:
- Episodes 0–300: mostly bandit (fast contextual learning)
- Episodes 300+: up to 70 % PG weight (deeper sequence patterns)

---

## Setup

### Requirements

- Python 3.10+
- numpy
- matplotlib

```bash
pip install numpy matplotlib
```

### Run

```bash
# Full training (1 000 sessions, ~1 second)
python3 train.py

# Fewer episodes for quick testing
python3 train.py --episodes 200

# Generate all plots (requires metrics.json)
python3 visualize.py
```

### Individual module tests

```bash
python3 environment.py       # sanity check: random session
python3 bandit.py            # 100-episode bandit test
python3 policy_gradient.py   # 100-episode REINFORCE test
python3 orchestrator.py      # 50-episode combined test
```

---

## Learning Results (1 000 episodes)

| Metric | Episode 1–50 | Episode 950–1000 |
|--------|:---:|:---:|
| Avg session reward | +4.3 | +5.6 |
| Genre hit rate | 67 % | **98 %** |
| Exploration rate | 62 % | **40 %** (naturally decaying) |

Bandit learned the correct ranking: `jazz (0.615) > lo-fi (0.599) > indie (0.550) > pop (0.433) > rock (0.410) > edm (0.313)`

---

## Output Files

| File | Description |
|------|-------------|
| `metrics.json` | Full per-episode training logs |
| `learning_curves.png` | 4-panel: cumulative reward, rolling session reward, genre hit rate, exploration rate |
| `genre_analysis.png` | Bandit belief convergence + genre selection share over time |
| `pg_entropy.png` | Policy gradient entropy decay (confidence growth) |

---

## Hidden User Preferences

The simulated user has these secret preferences (agent must learn):

| Genre | Preference | Mood (pref) | Tempo (pref) |
|-------|:---:|---|---|
| jazz | 0.90 ★ | chill (0.85) | slow (0.80) |
| lo-fi | 0.85 ★ | melancholic (0.70) | medium (0.60) |
| indie | 0.70 ★ | upbeat (0.50) | fast (0.30) |
| pop | 0.40 | | |
| rock | 0.30 | | |
| edm | 0.10 | | |

Reward is stochastic: `listen_through ~ Beta(p·5, (1−p)·5)` where `p` is the weighted preference score. This means the agent must average over many interactions rather than memorising individual outcomes.

---

## File Overview

```
environment.py       # Song catalog, SimulatedUser, MusicEnvironment (RL interface)
bandit.py            # ThompsonSamplingBandit + UCBBandit (alternative)
policy_gradient.py   # LinearSoftmaxPolicy + REINFORCEAgent
orchestrator.py      # MusicRecommendationOrchestrator (combines both agents)
train.py             # Training loop, CLI flags, saves metrics.json
visualize.py         # Generates all PNG learning-curve plots
```
