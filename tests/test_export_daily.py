"""Unit tests verifying exported daily Parquet logs reproduce frozen metrics exactly."""

import numpy as np
import pandas as pd
import pytest

from raopa.config import CASH_COL, DEV_END, DEV_START, PROJECT_ROOT, TEST_END, TEST_START
from raopa.data import load_snapshot
from raopa.evaluation import compute_metrics

RESULTS_DIR = PROJECT_ROOT / "results"
DAILY_DIR = RESULTS_DIR / "daily"


@pytest.mark.skipif(
    not (DAILY_DIR / "Contextual_Risk.parquet").exists(),
    reason="Daily Parquet exports not generated yet",
)
def test_exported_daily_parquet_matches_frozen_dev_and_test_metrics():
    _, returns, _ = load_snapshot(verify_hash=True)
    cash_series = returns[CASH_COL]

    dev_csv = pd.read_csv(RESULTS_DIR / "dev_metrics.csv").set_index("strategy")
    test_csv = pd.read_csv(RESULTS_DIR / "test_metrics.csv").set_index("strategy")

    for name in test_csv.index:
        path = DAILY_DIR / f"{name}.parquet"
        assert path.exists(), f"Missing exported daily Parquet for {name}"
        df = pd.read_parquet(path)
        assert df.index.is_monotonic_increasing
        assert set(df["split"].unique()) == {"dev", "test"}

        for split_start, split_end, expected in [
            (DEV_START, DEV_END, dev_csv),
            (TEST_START, TEST_END, test_csv),
        ]:
            recomputed = compute_metrics(df.loc[split_start:split_end], cash_series)
            for metric, val in recomputed.items():
                exp = float(expected.loc[name, metric])
                if np.isnan(val) and np.isnan(exp):
                    continue
                assert np.isclose(val, exp, rtol=1e-10, atol=1e-12), (
                    f"{name} {metric}: {val} != {exp}"
                )


@pytest.mark.skipif(
    not (DAILY_DIR / "context_features.parquet").exists(),
    reason="context_features.parquet not generated yet",
)
def test_exported_context_features_complete():
    ctx = pd.read_parquet(DAILY_DIR / "context_features.parquet")
    expected_cols = {"spy_ret_21d", "spy_vol_21d", "avg_corr_63d", "spy_dd_252d", "cash_return", "split"}
    assert expected_cols.issubset(set(ctx.columns))
    assert not ctx[["spy_ret_21d", "spy_vol_21d", "avg_corr_63d", "spy_dd_252d", "cash_return"]].isna().any().any()
