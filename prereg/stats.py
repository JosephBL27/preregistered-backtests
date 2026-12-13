"""Statistics for deciding whether a backtest found anything.

Sharpe ratios here are per period unless a name says annual. References:
Bailey and Lopez de Prado (2012, 2014) for the probabilistic and deflated
Sharpe ratios and the minimum track record; Holm (1979); Benjamini and
Hochberg (1995); Hansen (2005) for the test of superior predictive ability;
Politis and Romano (1994) for the stationary bootstrap.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import kurtosis, norm, skew

EULER_GAMMA = 0.5772156649015329


def sharpe(returns, periods_per_year: int = 252) -> float:
    r = np.asarray(returns, float)
    return float(r.mean() / r.std(ddof=1) * math.sqrt(periods_per_year))


def years_to_detect(annual_sharpe, t: float = 2.0):
    """Years of data before a true annual Sharpe shows a t-statistic of ``t`` (iid returns: t = SR * sqrt(years))."""
    return (t / np.asarray(annual_sharpe, float)) ** 2


def _sr_std(sr, g3, g4, n):
    return math.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr * sr, 1e-12) / (n - 1))


def probabilistic_sharpe(returns, sr_benchmark: float = 0.0) -> float:
    """P(true per-period Sharpe > benchmark), allowing for skew and fat tails."""
    r = np.asarray(returns, float)
    sr = r.mean() / r.std(ddof=1)
    g3, g4 = skew(r), kurtosis(r, fisher=False)
    return float(norm.cdf((sr - sr_benchmark) / _sr_std(sr, g3, g4, len(r))))


def expected_max_sharpe(n_trials: int, sr_variance: float) -> float:
    """Expected best per-period Sharpe among n independent zero-skill trials whose Sharpes have this variance."""
    if n_trials < 2:
        return 0.0
    z1 = norm.ppf(1 - 1 / n_trials)
    z2 = norm.ppf(1 - 1 / (n_trials * math.e))
    return float(math.sqrt(sr_variance) * ((1 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))


def deflated_sharpe(returns, n_trials: int, sr_variance: float) -> float:
    """PSR against the best Sharpe that luck alone would produce after ``n_trials`` attempts."""
    return probabilistic_sharpe(returns, expected_max_sharpe(n_trials, sr_variance))


def min_track_record(returns, sr_benchmark: float = 0.0, alpha: float = 0.05) -> float:
    """Observations needed before PSR clears 1 - alpha, at the observed Sharpe, skew and kurtosis."""
    r = np.asarray(returns, float)
    sr = r.mean() / r.std(ddof=1)
    if sr <= sr_benchmark:
        return math.inf
    g3, g4 = skew(r), kurtosis(r, fisher=False)
    return float(1 + (1 - g3 * sr + (g4 - 1) / 4 * sr * sr) * (norm.ppf(1 - alpha) / (sr - sr_benchmark)) ** 2)


def holm(pvalues):
    """Holm step-down adjusted p-values (family-wise error)."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def benjamini_hochberg(pvalues):
    """BH adjusted p-values (false discovery rate)."""
    p = np.asarray(pvalues, float)
    m = len(p)
    order = np.argsort(p)[::-1]
    adj = np.empty(m)
    running = 1.0
    for k, i in enumerate(order):
        rank = m - k
        running = min(running, p[i] * m / rank)
        adj[i] = running
    return adj


def stationary_bootstrap(n: int, mean_block: float, rng) -> np.ndarray:
    """Index path of one stationary-bootstrap resample (random block lengths, geometric with this mean)."""
    idx = np.empty(n, dtype=int)
    idx[0] = rng.integers(n)
    restart = rng.random(n) < 1.0 / mean_block
    fresh = rng.integers(n, size=n)
    for t in range(1, n):
        idx[t] = fresh[t] if restart[t] else (idx[t - 1] + 1) % n
    return idx


def spa_test(excess, n_boot: int = 2000, mean_block: float = 10.0, seed: int = 0) -> dict:
    """Hansen's test for superior predictive ability.

    ``excess`` is a (T, K) array: each column is one candidate's return minus
    the benchmark's, period by period. The null is that no candidate beats
    the benchmark. Returns the studentised statistic and the consistent
    p-value, which accounts for every candidate tried, including the bad
    ones, without letting hopeless candidates inflate the p-value.
    """
    d = np.asarray(excess, float)
    if d.ndim == 1:
        d = d[:, None]
    T, K = d.shape
    rng = np.random.default_rng(seed)
    mean = d.mean(axis=0)
    boots = np.empty((n_boot, K))
    for b in range(n_boot):
        boots[b] = d[stationary_bootstrap(T, mean_block, rng)].mean(axis=0)
    omega = np.sqrt(T) * boots.std(axis=0, ddof=1)
    omega = np.where(omega > 0, omega, np.inf)
    stat = max(0.0, float(np.max(np.sqrt(T) * mean / omega)))
    threshold = -np.sqrt(2 * np.log(np.log(T))) * omega / np.sqrt(T)
    mu_c = np.where(mean >= threshold, mean, 0.0)            # Hansen's consistent recentring
    centred = np.sqrt(T) * (boots - mu_c) / omega
    boot_stats = np.maximum(0.0, centred.max(axis=1))
    return dict(statistic=stat, p_value=float(np.mean(boot_stats >= stat)), n_candidates=K, n_obs=T)
