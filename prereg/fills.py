"""Backtest P&L at every fill between mid and the far side of the quote.

A backtest marked at mid assumes free trading. Real orders on options pay
part of the bid-ask spread, and the part depends on the structure and on how
patiently the order is worked. ``ladder`` reprices the same trades at a range
of fill fractions f, in half-spreads from mid: f = 0 is mid, f = 1 is the
natural (buying at the ask, selling at the bid). ``breakeven_fill`` returns
the fill at which the edge is gone.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LADDER = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)


def pnl_at_fill(trades: pd.DataFrame, f: float) -> pd.Series:
    """Per-trade P&L in dollars.

    Columns: ``mid_pnl`` (P&L at mid on both ends, per unit), ``entry_half_spread``,
    ``exit_half_spread`` (per unit; 0 for a trade held to expiry), ``units``
    (contracts times multiplier).
    """
    cost = f * (trades["entry_half_spread"] + trades["exit_half_spread"])
    return (trades["mid_pnl"] - cost) * trades["units"]


def ladder(trades: pd.DataFrame, fills=LADDER) -> pd.DataFrame:
    rows = []
    for f in fills:
        p = pnl_at_fill(trades, f)
        rows.append(dict(fill=f, total=float(p.sum()), mean=float(p.mean()), win_rate=float((p > 0).mean()),
                         worst=float(p.min())))
    return pd.DataFrame(rows)


def breakeven_fill(trades: pd.DataFrame) -> float:
    """Fill fraction at which total P&L is zero. Total P&L is linear in f: A - f * B."""
    A = float((trades["mid_pnl"] * trades["units"]).sum())
    B = float(((trades["entry_half_spread"] + trades["exit_half_spread"]) * trades["units"]).sum())
    if B == 0:
        return np.inf if A > 0 else 0.0
    return A / B
