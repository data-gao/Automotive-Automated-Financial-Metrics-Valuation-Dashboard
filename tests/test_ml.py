"""Unit tests for ML direction classification, clustering, and valuation regression."""

import numpy as np
import pandas as pd

from src.ml_engine import (
    build_ml_feature_dataset,
    run_direction_classifier,
    run_peer_clustering,
    run_valuation_regression,
)


def _make_synthetic_prices(n_days: int = 160) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2025-01-01", periods=n_days)
    rows = []
    for sym in ["BMW.DE", "1211.HK", "TSLA", "VT"]:
        rets = rng.normal(0.0005, 0.02, size=n_days)
        prices = 100.0 * np.cumprod(1.0 + rets)
        vols = rng.integers(1_000_000, 5_000_000, size=n_days)
        for d, p, v in zip(dates, prices, vols):
            rows.append({"date": d, "ticker": sym, "close": float(p), "volume": float(v)})
    return pd.DataFrame(rows)


def _make_synthetic_summary() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "ticker": "BMW.DE",
                "name": "BMW Group",
                "region": "Europe",
                "category": "OEM",
                "ebitda_margin": 0.14,
                "rd_intensity": 0.05,
                "roic": 0.11,
                "ev_to_sales": 0.7,
                "ev_to_ebitda": 5.2,
                "net_debt_to_ebitda": 1.2,
            },
            {
                "ticker": "1211.HK",
                "name": "BYD Company",
                "region": "China",
                "category": "OEM",
                "ebitda_margin": 0.15,
                "rd_intensity": 0.07,
                "roic": 0.16,
                "ev_to_sales": 0.9,
                "ev_to_ebitda": 6.0,
                "net_debt_to_ebitda": -0.3,
            },
            {
                "ticker": "TSLA",
                "name": "Tesla",
                "region": "Global Benchmark",
                "category": "OEM",
                "ebitda_margin": 0.13,
                "rd_intensity": 0.06,
                "roic": 0.14,
                "ev_to_sales": 12.0,
                "ev_to_ebitda": 90.0,
                "net_debt_to_ebitda": -1.5,
            },
            {
                "ticker": "MBG.DE",
                "name": "Mercedes-Benz",
                "region": "Europe",
                "category": "OEM",
                "ebitda_margin": 0.11,
                "rd_intensity": 0.05,
                "roic": 0.09,
                "ev_to_sales": 0.8,
                "ev_to_ebitda": 7.1,
                "net_debt_to_ebitda": 1.5,
            },
            {
                "ticker": "0175.HK",
                "name": "Geely",
                "region": "China",
                "category": "OEM",
                "ebitda_margin": 0.10,
                "rd_intensity": 0.05,
                "roic": 0.12,
                "ev_to_sales": 0.5,
                "ev_to_ebitda": 3.0,
                "net_debt_to_ebitda": -0.5,
            },
        ]
    )


def test_direction_classifier_both_targets():
    prices = _make_synthetic_prices(160)
    summary = _make_synthetic_summary()
    feat_df = build_ml_feature_dataset(prices, summary)
    assert not feat_df.empty
    assert "rsi_14" in feat_df.columns
    assert "target_next_day_up" in feat_df.columns
    assert "target_5d_outperform" in feat_df.columns

    res_1d = run_direction_classifier(feat_df, target_col="target_next_day_up")
    assert len(res_1d.metrics_table) == 4
    assert res_1d.train_size > 0 and res_1d.test_size > 0
    assert not res_1d.latest_signals.empty

    res_5d = run_direction_classifier(feat_df, target_col="target_5d_outperform")
    assert len(res_5d.metrics_table) == 4


def test_clustering_and_regression():
    summary = _make_synthetic_summary()
    cluster_df, sil_df, explained = run_peer_clustering(summary, n_clusters=2)
    assert "cluster" in cluster_df.columns
    assert len(sil_df) >= 1
    assert len(explained) == 2

    reg_df, reg_metrics = run_valuation_regression(summary, target_multiple="ev_to_sales")
    assert "predicted_ridge" in reg_df.columns
    assert "ridge_loocv_mae" in reg_metrics
