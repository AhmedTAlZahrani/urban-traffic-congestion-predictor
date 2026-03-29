import pytest
import pandas as pd
from src.features import add_calendar_features, add_lag_features, add_rolling


# --------------- add_calendar_features ---------------

@pytest.mark.parametrize("ts_str, expected_hour, expected_dow, expected_weekend", [
    ("2025-01-06 08:30:00", 8, 0, 0),   # Monday
    ("2025-01-10 23:00:00", 23, 4, 0),   # Friday
    ("2025-01-11 14:15:00", 14, 5, 1),   # Saturday
    ("2025-01-12 00:00:00", 0, 6, 1),    # Sunday
])
def test_add_calendar_features(ts_str, expected_hour, expected_dow, expected_weekend):
    df = pd.DataFrame({"ts": [ts_str]})
    result = add_calendar_features(df.copy(), "ts")
    assert result["hour"].iloc[0] == expected_hour
    assert result["dow"].iloc[0] == expected_dow
    assert result["is_weekend"].iloc[0] == expected_weekend


def test_add_calendar_features_already_datetime():
    """If column is already datetime, it should still work without re-parsing."""
    df = pd.DataFrame({"ts": pd.to_datetime(["2025-03-15 12:00:00"])})
    result = add_calendar_features(df.copy(), "ts")
    assert result["hour"].iloc[0] == 12
    assert result["dow"].iloc[0] == 5  # Saturday
    assert result["is_weekend"].iloc[0] == 1


# --------------- add_lag_features ---------------

def _make_segment_df(n=20):
    """Helper: single segment with sequential 5-min timestamps and a simple target."""
    ts = pd.date_range("2025-01-01", periods=n, freq="5min")
    return pd.DataFrame({
        "timestamp": ts,
        "segment": "A",
        "congestion_score": range(n),
    })


@pytest.mark.parametrize("lag_minutes, expected_shift", [
    (5, 1),
    (15, 3),
    (30, 6),
])
def test_add_lag_features(lag_minutes, expected_shift):
    df = _make_segment_df(20)
    result = add_lag_features(df.copy(), "segment", "congestion_score", [lag_minutes])
    col = f"congestion_score_lag{lag_minutes}"
    assert col in result.columns
    # First `expected_shift` rows should be NaN (no history)
    assert result[col].isna().sum() == expected_shift
    # After the NaN rows, value should equal the original shifted back
    idx = expected_shift
    assert result[col].iloc[idx] == pytest.approx(result["congestion_score"].iloc[idx] - expected_shift)


def test_add_lag_features_multiple_lags():
    df = _make_segment_df(20)
    result = add_lag_features(df.copy(), "segment", "congestion_score", [5, 10])
    assert "congestion_score_lag5" in result.columns
    assert "congestion_score_lag10" in result.columns


# --------------- add_rolling ---------------

@pytest.mark.parametrize("window", [3, 5])
def test_add_rolling(window):
    df = _make_segment_df(20)
    result = add_rolling(df.copy(), "segment", "congestion_score", [window])
    col = f"congestion_score_rmean{window}"
    assert col in result.columns
    # The rolling mean at position window-1 should be the mean of first `window` values
    expected = sum(range(window)) / window
    assert result[col].iloc[window - 1] == pytest.approx(expected)


def test_add_rolling_multiple_windows():
    df = _make_segment_df(20)
    result = add_rolling(df.copy(), "segment", "congestion_score", [3, 7])
    assert "congestion_score_rmean3" in result.columns
    assert "congestion_score_rmean7" in result.columns
