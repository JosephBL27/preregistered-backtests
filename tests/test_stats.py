import math

import numpy as np

from prereg import stats


def test_years_to_detect_matches_the_square_law():
    assert math.isclose(stats.years_to_detect(1.0, t=2.0), 4.0)
    assert math.isclose(stats.years_to_detect(0.5, t=3.0), 36.0)


def test_psr_is_one_half_at_the_benchmark_and_rises_with_sample_size():
    rng = np.random.default_rng(1)
    r = rng.normal(0.0005, 0.01, 2000)
    sr = r.mean() / r.std(ddof=1)
    assert abs(stats.probabilistic_sharpe(r, sr) - 0.5) < 1e-9
    assert stats.probabilistic_sharpe(r[:500], 0.0) < stats.probabilistic_sharpe(r, 0.0)


def test_fat_left_tails_lower_the_psr():
    rng = np.random.default_rng(2)
    base = rng.normal(0.001, 0.01, 1000)
    crashy = base.copy()
    crashy[::100] -= 0.06               # ten crash days, then rescale to the same mean and std
    crashy = (crashy - crashy.mean()) / crashy.std(ddof=1) * base.std(ddof=1) + base.mean()
    assert stats.probabilistic_sharpe(crashy) < stats.probabilistic_sharpe(base)


def test_expected_max_of_noise_matches_simulation():
    rng = np.random.default_rng(3)
    n_obs, n_trials = 504, 200
    sims = rng.normal(0, 0.01, size=(300, n_trials, n_obs))
    best = (sims.mean(axis=2) / sims.std(axis=2, ddof=1)).max(axis=1).mean()
    assert abs(stats.expected_max_sharpe(n_trials, 1 / (n_obs - 1)) - best) / best < 0.06


def test_deflated_sharpe_falls_as_trials_grow():
    rng = np.random.default_rng(4)
    r = rng.normal(0.0008, 0.01, 504)
    v = 1 / 503
    vals = [stats.deflated_sharpe(r, n, v) for n in (1, 10, 100, 10_000)]
    assert all(a > b for a, b in zip(vals, vals[1:]))


def test_min_track_record_is_longer_for_weaker_edges():
    rng = np.random.default_rng(5)
    noise = rng.normal(0, 0.01, 1000)
    assert stats.min_track_record(noise + 0.002) < stats.min_track_record(noise + 0.0007)


def test_holm_and_bh_on_a_textbook_example():
    p = [0.01, 0.04, 0.03, 0.005]
    assert np.allclose(stats.holm(p), [0.03, 0.06, 0.06, 0.02])
    assert np.allclose(stats.benjamini_hochberg(p), [0.02, 0.04, 0.04, 0.02])


def test_spa_keeps_quiet_on_noise_and_finds_a_real_edge():
    rng = np.random.default_rng(6)
    noise = rng.normal(0, 0.01, size=(750, 40))
    assert stats.spa_test(noise, n_boot=500)["p_value"] > 0.05
    edge = noise.copy()
    edge[:, 7] += 0.0025
    assert stats.spa_test(edge, n_boot=500)["p_value"] < 0.01


def test_stationary_bootstrap_has_the_requested_mean_block():
    rng = np.random.default_rng(7)
    idx = stats.stationary_bootstrap(200_000, 8.0, rng)
    breaks = np.mean(np.diff(idx) != 1)
    assert abs(1 / breaks - 8.0) < 0.3
