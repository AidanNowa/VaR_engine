"""Tests for rolling volatility."""

import numpy as np
import pandas as pd
import pytest

from src.volatility import rolling_volatility, volatility_persistence

ANNUALIZATION = np.sqrt(252)
WINDOW = 21

def _returns(values, start="2020-01-01"):
    n = len(next(iter(values.values())))
    return pd.DataFrame(values, index=pd.date_range(start, periods=n, freq="D"))


def test_constant_returns_have_zero_volatility():
    """A series that never varies has no volatility."""
    r = _returns({"A": [0.01] * 30})
    v = rolling_volatility(r, window=10)
    assert v["A"].dropna().eq(0.0).all()


def test_leading_nans_equal_window_minus_one():
    r = _returns({"A": np.linspace(0.0, 0.05, 40)})
    v = rolling_volatility(r, window=10)
    assert v["A"].isna().sum() == 9
    assert v.index.equals(r.index)


def test_annualize_is_sqrt_252_times_raw():
    r = _returns({"A": np.random.default_rng(0).normal(0, 0.01, 60)})
    raw = rolling_volatility(r, window=20, annualize=False)
    ann = rolling_volatility(r, window=20, annualize=True)
    assert np.allclose(ann.dropna(), raw.dropna() * ANNUALIZATION)


def test_matches_numpy_on_a_known_window():
    """Independent check against numpy's sample std over the same slice."""
    vals = [0.01, -0.02, 0.015, -0.005, 0.03, -0.01, 0.02, 0.0]
    r = _returns({"A": vals})
    v = rolling_volatility(r, window=4, annualize=False)
    # the window ending at position 3 covers positions 0..3
    expected = np.std(vals[0:4], ddof=1)
    assert v["A"].iloc[3] == pytest.approx(expected)


def test_window_is_respected():
    r = _returns({"A": np.random.default_rng(1).normal(0, 0.01, 50)})
    short = rolling_volatility(r, window=5)
    long = rolling_volatility(r, window=25)
    assert short["A"].isna().sum() == 4
    assert long["A"].isna().sum() == 24


def test_no_lookahead():
    """Volatility at date T must not move when a FUTURE return changes.

    rolling(window) looks strictly backwards, so perturbing a later return
    cannot touch an earlier estimate. This is the invariant that has to hold
    before this function feeds a VaR forecast.
    """
    r = _returns({"A": list(np.random.default_rng(2).normal(0, 0.01, 40))})
    before = rolling_volatility(r, window=10)

    perturbed = r.copy()
    perturbed.iloc[30, 0] = 0.5          # change the future
    after = rolling_volatility(perturbed, window=10)

    cutoff = r.index[29]
    pd.testing.assert_frame_equal(before.loc[:cutoff], after.loc[:cutoff])


def _iid_returns(n=4000, seed=0):
    """Constant-volatility returns: no genuine volatility persistence."""
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(0, 0.01, n),
                     index=pd.date_range("2005-01-03", periods=n, freq="D"))


def _persistent_vol_returns(n=4000, seed=0, phi=0.99):
    """Returns whose volatility follows a persistent AR(1) in logs."""
    rng = np.random.default_rng(seed)
    log_sigma = np.zeros(n)
    for i in range(1, n):
        log_sigma[i] = phi * log_sigma[i - 1] + rng.normal(0, 0.15)
    sigma = 0.01 * np.exp(log_sigma)
    return pd.Series(rng.normal(0, 1, n) * sigma,
                     index=pd.date_range("2005-01-03", periods=n, freq="D"))


def test_returns_all_expected_fields():
    out = volatility_persistence(_persistent_vol_returns(), window=WINDOW)
    for stat in ["slope", "intercept", "half_life_days",
                 "r_squared", "long_run_vol", "n"]:
        assert f"{stat}_overlapping" in out.index
        assert f"{stat}_nonoverlapping" in out.index
    assert out["window"] == WINDOW


def test_overlapping_half_life_matches_its_own_slope():
    """One step of the full series is one day, so step_days must be 1."""
    out = volatility_persistence(_persistent_vol_returns(), window=WINDOW)
    expected = np.log(0.5) / np.log(out["slope_overlapping"])
    assert out["half_life_days_overlapping"] == pytest.approx(expected)


def test_nonoverlapping_half_life_is_in_days_not_periods():
    """One step of the subsampled series is `window` days.

    Without the step_days multiplication this would report ~1.4 instead of
    ~30 -- a plausible-looking number that is wrong by a factor of 21.
    """
    out = volatility_persistence(_persistent_vol_returns(), window=WINDOW)
    expected = np.log(0.5) / np.log(out["slope_nonoverlapping"]) * WINDOW
    assert out["half_life_days_nonoverlapping"] == pytest.approx(expected)
    assert out["half_life_days_nonoverlapping"] > WINDOW


def test_half_life_scales_with_window_not_with_period_count():
    """Changing the window must not change the units of the answer."""
    r = _persistent_vol_returns()
    for w in (5, 21, 63):
        out = volatility_persistence(r, window=w)
        expected = np.log(0.5) / np.log(out["slope_nonoverlapping"]) * w
        assert out["half_life_days_nonoverlapping"] == pytest.approx(expected)
        assert out["window"] == w


def test_overlap_fabricates_persistence_in_iid_returns():
    """The whole reason both fits exist.

    These returns have constant volatility -- there is no persistence to
    find. The overlapping fit reports a high slope anyway, because
    consecutive windows share 20 of 21 days. The non-overlapping fit,
    where no two observations share a day, correctly reports near zero.
    """
    out = volatility_persistence(_iid_returns(), window=WINDOW)
    assert out["slope_overlapping"] > 0.80
    assert abs(out["slope_nonoverlapping"]) < 0.30


def test_genuine_persistence_is_seen_by_both_fits():
    out = volatility_persistence(_persistent_vol_returns(), window=WINDOW)
    assert out["slope_overlapping"] > 0.90
    assert out["slope_nonoverlapping"] > 0.60


def test_nonoverlapping_sample_is_about_n_over_window():
    out = volatility_persistence(_persistent_vol_returns(), window=WINDOW)
    expected = out["n_overlapping"] / WINDOW
    assert abs(out["n_nonoverlapping"] - expected) <= 2


def test_long_run_vol_roughly_agrees_between_fits():
    """Both fits estimate the same unconditional level, on different samples."""
    out = volatility_persistence(_persistent_vol_returns(), window=WINDOW)
    assert out["long_run_vol_overlapping"] == pytest.approx(
        out["long_run_vol_nonoverlapping"], rel=0.25
    )


def test_dataframe_input_raises():
    r = pd.DataFrame({"AAA": [0.01, -0.01] * 500, "BBB": [0.02, -0.02] * 500},
                     index=pd.date_range("2005-01-03", periods=1000, freq="D"))
    with pytest.raises(ValueError):
        volatility_persistence(r)
