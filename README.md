# preregistered-backtests

[![tests](https://github.com/JosephBL27/preregistered-backtests/actions/workflows/tests.yml/badge.svg)](https://github.com/JosephBL27/preregistered-backtests/actions/workflows/tests.yml)

A backtest is a search, and a search finds something whether or not anything is there. This library holds a strategy to the standard it would face with someone else's money behind it: the test is frozen before its data exists, the record cannot be quietly edited, the Sharpe ratio is judged against how many things were tried, and the P&L is shown at the fills a real order would get.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/max_of_noise-dark.png">
  <img alt="Expected best annual Sharpe ratio among N strategies with no edge, two years of daily returns, rising from about 1.1 at 10 strategies to about 2.7 at 10,000, with simulated points on the curve" src="figures/max_of_noise-light.png">
</picture>

Try ten thousand strategies with no edge at all on two years of daily data and the best one shows a Sharpe ratio of about 2.7. That number is the bar a real result has to clear, and it is the reason the tools below exist. They come out of an options research program where several thousand strategy cells were tested this way and the honest answer for almost all of them was "cannot tell yet".

## What is in it

**Registrations** (`prereg/registry.py`). `freeze()` pins whole files by sha256 and individual functions by a hash of their syntax tree, along with the hypothesis, metric, decision rule, significance level and the first out-of-sample date. Reformatting code or rewording a docstring leaves a registration intact; changing a default argument, a decorator or a comparison breaks it. `verify()` lists everything that moved.

**Forward ledger.** An append-only JSON-lines file where each entry carries the hash of the one before it. `append()` checks the registration first and refuses entries once the pinned code has changed, entries dated before the out-of-sample start, and dates out of order. `check_chain()` catches any past entry that was edited. There is no re-pin: a changed strategy is a new registration with its own record.

**Statistics** (`prereg/stats.py`).

- Probabilistic Sharpe ratio, which discounts skew and fat tails, and the minimum track record length that goes with it (Bailey and López de Prado, 2012).
- Deflated Sharpe ratio: the PSR against the expected best Sharpe of N zero-skill trials (Bailey and López de Prado, 2014). A test checks the closed form against simulation to within 6%.
- Holm and Benjamini-Hochberg adjusted p-values.
- Hansen's (2005) test for superior predictive ability, on a stationary bootstrap (Politis and Romano, 1994), with the consistent recentring so that adding hopeless candidates does not dilute the p-value.
- `years_to_detect`: t ≈ Sharpe × √years for independent returns, which is the whole problem in one line.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/years_to_detect-dark.png">
  <img alt="Years of data needed for a true Sharpe ratio to reach t = 2 and t = 3, on a log scale, with two years marked" src="figures/years_to_detect-light.png">
</picture>

A true Sharpe of 1 needs 4 years of data to reach t = 2 and 9 years to reach t = 3. Two years of data put it at t ≈ 1.4.

**Fill ladder** (`prereg/fills.py`). The same trades priced at every fill from mid to the far side of the quote. `breakeven_fill()` returns the fill, in half-spreads paid, at which the edge is gone.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/fill_ladder-dark.png">
  <img alt="Total P&L of 400 simulated short-premium option trades at six fills from mid to natural, positive at mid and negative at natural, breaking even at about half the half-spread" src="figures/fill_ladder-light.png">
</picture>

In the simulated short-premium book above, 400 trades make +$2,941 at mid and lose $2,612 at the natural, and the edge is gone once each order pays 53% of the half-spread. Win rate barely moves along the way, which is why it says so little about whether a book of options trades makes money.

## Quick start

```bash
pip install -e ".[dev]"
pytest -q
python examples/forward_test_demo.py
```

The example freezes a toy strategy, records three out-of-sample days, then edits the entry threshold after the fact:

```
frozen rich-iv-put-spreads: eddc5f75c0d1
recorded 2027-01-04: +41.0  (6675ae56d320)
recorded 2027-01-05: -12.5  (0f79d77bb8f2)
recorded 2027-01-06: +8.0  (cd335b9fad62)
edited the threshold after seeing three days
verify says: ['strategy.py::entry_rule: changed since the freeze']
next append refused: strategy.py::entry_rule: changed since the freeze
chain check on the honest entries: intact
```

```python
from prereg import deflated_sharpe, spa_test, holm

deflated_sharpe(daily_returns, n_trials=500, sr_variance=1 / (len(daily_returns) - 1))
spa_test(candidates_minus_benchmark)        # (T, K) array of excess returns
holm(pvalues)
```

## Layout

```
prereg/
  registry.py   freeze, verify, the hash-chained forward ledger
  stats.py      PSR, deflated Sharpe, minimum track record, Holm, BH, SPA, stationary bootstrap
  fills.py      P&L ladder from mid to natural, break-even fill
examples/       forward test from registration to refusal
scripts/        figures (all inputs simulated with fixed seeds)
tests/          22 tests
```

## Limitations

The deflated Sharpe ratio treats trials as independent; overlapping strategies make the effective number of trials smaller than the count, and the right correction depends on how correlated they are. `years_to_detect` assumes independent returns. The registry pins code, not data: it cannot tell whether the data feeding a pinned function changed.

## References

- S. Holm (1979), A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics* 6.
- Y. Benjamini and Y. Hochberg (1995), Controlling the false discovery rate. *Journal of the Royal Statistical Society B* 57.
- D. Politis and J. Romano (1994), The stationary bootstrap. *Journal of the American Statistical Association* 89.
- P. R. Hansen (2005), A test for superior predictive ability. *Journal of Business & Economic Statistics* 23.
- D. Bailey and M. López de Prado (2012), The Sharpe ratio efficient frontier. *Journal of Risk* 15.
- D. Bailey and M. López de Prado (2014), The deflated Sharpe ratio. *Journal of Portfolio Management* 40.

MIT licence.
