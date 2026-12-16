import numpy as np
import pandas as pd

from prereg.fills import breakeven_fill, ladder, pnl_at_fill


def book():
    return pd.DataFrame(dict(mid_pnl=[0.30, 0.25, -1.10, 0.40, 0.35],
                             entry_half_spread=[0.05, 0.05, 0.06, 0.05, 0.05],
                             exit_half_spread=[0.0, 0.04, 0.10, 0.0, 0.04],
                             units=[100, 100, 100, 100, 100]))


def test_mid_and_natural_ends_of_the_ladder():
    t = book()
    lad = ladder(t)
    assert np.isclose(lad.loc[lad.fill == 0.0, "total"].item(), 20.0)
    natural = float((t.mid_pnl - t.entry_half_spread - t.exit_half_spread).mul(t.units).sum())
    assert np.isclose(lad.loc[lad.fill == 1.0, "total"].item(), natural)


def test_total_is_linear_in_the_fill_and_breakeven_zeroes_it():
    t = book()
    f = breakeven_fill(t)
    assert 0 < f < 1
    assert abs(pnl_at_fill(t, f).sum()) < 1e-9
