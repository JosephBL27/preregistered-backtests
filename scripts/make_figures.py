"""Rebuild every figure in figures/. All inputs are simulated, so the figures reproduce exactly.

    python scripts/make_figures.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import style  # noqa: E402
from prereg import breakeven_fill, expected_max_sharpe, ladder, years_to_detect  # noqa: E402

OUT = ROOT / "figures"


def fig_years(theme):
    t = style.apply(theme)
    sr = np.linspace(0.25, 3.0, 200)
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.plot(sr, years_to_detect(sr, 2.0), color=t["s1"])
    ax.plot(sr, years_to_detect(sr, 3.0), color=t["s2"])
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 5, 10, 20, 50, 100])
    ax.set_yticklabels(["½", "1", "2", "5", "10", "20", "50", "100"])
    ax.axhline(2, color=t["axis"], linewidth=0.9)
    ax.text(2.95, 2.15, "two years of data", color=t["ink2"], fontsize=9, ha="right", va="bottom")
    ax.text(0.62, years_to_detect(0.62, 2.0), "  t = 2", color=t["s1"], fontsize=9.5, va="bottom")
    ax.text(1.75, years_to_detect(1.75, 3.0), "  t = 3", color=t["s2"], fontsize=9.5, va="bottom")
    for s0, tt, col, off, ha in ((1.0, 2.0, t["s1"], (-9, -4), "right"), (1.0, 3.0, t["s2"], (8, 6), "left")):
        y = float(years_to_detect(s0, tt))
        ax.plot([s0], [y], "o", color=col, markersize=6)
        ax.annotate(f"Sharpe 1: {y:.0f} years", xy=(s0, y), xytext=off, textcoords="offset points",
                    color=t["ink2"], fontsize=9, ha=ha, va="top" if ha == "right" else "baseline")
    ax.set_xlabel("true annual Sharpe ratio")
    ax.set_ylabel("years of data needed")
    fig.suptitle("How long a real edge takes to show up: t ≈ Sharpe × √years, so two years cannot confirm a Sharpe of 1",
                 x=0.01, ha="left", fontsize=12, color=t["ink"])
    style.save(fig, str(OUT / "years_to_detect"), theme)
    plt.close(fig)


def fig_noise(theme, sim):
    t = style.apply(theme)
    n_obs = 504
    N = np.unique(np.geomspace(2, 20_000, 120).astype(int))
    curve = np.array([expected_max_sharpe(n, 1 / (n_obs - 1)) for n in N]) * math.sqrt(252)
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.plot(N, curve, color=t["s1"])
    ax.plot(sim.n, sim.best, "o", color=t["s2"], markersize=7)
    ax.set_xscale("log")
    ax.set_xlabel("strategies tried (each with zero true edge)")
    ax.set_ylabel("best annual Sharpe found")
    i = int(np.argmin(np.abs(N - 10_000)))
    s10k = float(sim.best[sim.n == 10_000].iloc[0])
    ax.annotate(f"10,000 tries: best looks like Sharpe {curve[i]:.1f} (simulated {s10k:.1f})", xy=(N[i], curve[i]), xytext=(-12, 10),
                textcoords="offset points", color=t["ink2"], fontsize=9, ha="right")
    ax.text(2.2, 1.75, "expected best, closed form", color=t["s1"], fontsize=9)
    ax.text(sim.n.iloc[1] * 1.2, sim.best.iloc[1] - 0.45, "simulated", color=t["s2"], fontsize=9)
    fig.suptitle("Search long enough and noise hands you a great backtest: two years of daily returns, no edge anywhere",
                 x=0.01, ha="left", fontsize=12, color=t["ink"])
    style.save(fig, str(OUT / "max_of_noise"), theme)
    plt.close(fig)


def simulate_noise(seed=11, n_obs=504, reps=40):
    rng = np.random.default_rng(seed)
    rows = []
    for n in (2, 10, 100, 1000, 10_000):
        best = []
        for _ in range(reps):
            r = rng.normal(0.0, 0.01, size=(n, n_obs))
            best.append((r.mean(axis=1) / r.std(axis=1, ddof=1)).max() * math.sqrt(252))
        rows.append(dict(n=n, best=float(np.mean(best))))
    return pd.DataFrame(rows)


def short_premium_book(seed=5, n=400):
    """A simulated short-premium options book: small steady wins at mid, rare large losses, real spreads."""
    rng = np.random.default_rng(seed)
    win = rng.random(n) > 0.06
    mid_pnl = np.where(win, rng.normal(0.32, 0.10, n), -rng.gamma(4.0, 0.9, n))
    entry_hs = rng.uniform(0.06, 0.14, n)
    held = rng.random(n) < 0.55
    exit_hs = np.where(held, 0.0, rng.uniform(0.05, 0.12, n))
    return pd.DataFrame(dict(mid_pnl=mid_pnl, entry_half_spread=entry_hs, exit_half_spread=exit_hs,
                             units=np.full(n, 100.0)))


def fig_ladder(theme, book):
    t = style.apply(theme)
    lad = ladder(book, fills=(0.0, 0.1, 0.25, 0.5, 0.75, 1.0))
    f_be = breakeven_fill(book)
    fig, ax = plt.subplots(figsize=(10, 4.4))
    colors = [t["s1"] if v >= 0 else t["s2"] for v in lad.total]
    x = np.arange(len(lad))
    ax.bar(x, lad.total / 1000, width=0.62, color=colors)
    lo, hi = lad.total.min() / 1000, lad.total.max() / 1000
    ax.set_ylim(lo * 1.32, hi * 1.3)   # room for the value labels inside the axes
    ax.axhline(0, color=t["axis"], linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(["mid", "10%", "25%", "50%", "75%", "natural"])
    ax.set_xlabel("fill, in half-spreads paid from mid")
    ax.set_ylabel("total P&L ($ thousands)")
    for xi, v in zip(x, lad.total):
        ax.text(xi, v / 1000 + (0.12 if v >= 0 else -0.12), f"{v / 1000:+.1f}k", ha="center",
                va="bottom" if v >= 0 else "top", color=t["ink2"], fontsize=9, zorder=4,
                bbox=dict(facecolor=t["surface"], edgecolor="none", pad=1.5))
    xb = np.interp(f_be, lad.fill, x)
    ax.axvline(xb, color=t["muted"], linestyle=(0, (4, 3)), linewidth=1.2)
    ax.text(xb, ax.get_ylim()[1] * 0.9, f"  breaks even at {100 * f_be:.0f}% of the half-spread", color=t["ink2"], fontsize=9)
    ax.grid(axis="x", visible=False)
    fig.suptitle(f"Same {len(book)} trades, six fills: the edge belongs to whoever gets filled near mid",
                 x=0.01, ha="left", fontsize=12, color=t["ink"])
    style.save(fig, str(OUT / "fill_ladder"), theme)
    plt.close(fig)
    return lad, f_be


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    sim = simulate_noise()
    book = short_premium_book()
    for theme in ("light", "dark"):
        fig_years(theme)
        fig_noise(theme, sim)
        lad, f_be = fig_ladder(theme, book)
    print(sim.round(2).to_string(index=False))
    print(lad.round(2).to_string(index=False))
    print(f"break-even fill {f_be:.3f}")
