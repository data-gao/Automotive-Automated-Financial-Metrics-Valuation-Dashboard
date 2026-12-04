"""Machine Learning engine: Direction Classification, Peer Clustering & Valuation Regression."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import LeaveOneOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TECHNICAL_FEATURES = [
    "ret_1d",
    "ret_5d",
    "ret_20d",
    "sma_5_ratio",
    "sma_20_ratio",
    "sma_60_ratio",
    "rsi_14",
    "vol_ratio_20d",
    "volatility_20d",
]

FUNDAMENTAL_FEATURES = [
    "ebitda_margin",
    "rd_intensity",
    "roic",
    "ev_to_sales",
    "net_debt_to_ebitda",
]


def _compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    """Compute Wilder-style Relative Strength Index (RSI) strictly causally."""
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def build_ml_feature_dataset(
    prices_df: pd.DataFrame,
    summary_metrics_df: pd.DataFrame,
    benchmark: str = "VT",
) -> pd.DataFrame:
    """Construct causal technical + fundamental features and discrete return labels.

    Targets:
      - `target_next_day_up`: 1 if close_{t+1} > close_t, else 0.
      - `target_5d_outperform`: 1 if 5-day forward stock return > 5-day forward benchmark return.
    """
    if prices_df.empty:
        return pd.DataFrame()

    df_p = prices_df.copy()
    df_p["date"] = pd.to_datetime(df_p["date"])
    df_p = df_p.sort_values(["ticker", "date"]).reset_index(drop=True)

    # Extract benchmark forward 5-day return
    bench = df_p[df_p["ticker"] == benchmark][["date", "close"]].copy()
    bench["bench_fwd_ret_5d"] = bench["close"].shift(-5) / bench["close"] - 1.0
    bench = bench[["date", "bench_fwd_ret_5d"]]

    stock_frames: List[pd.DataFrame] = []
    for ticker, grp in df_p[df_p["ticker"] != benchmark].groupby("ticker"):
        g = grp.sort_values("date").copy()
        close = g["close"]
        vol = g["volume"].replace(0, np.nan)

        g["ret_1d"] = close.pct_change(1)
        g["ret_5d"] = close.pct_change(5)
        g["ret_20d"] = close.pct_change(20)

        sma_5 = close.rolling(5).mean()
        sma_20 = close.rolling(20).mean()
        sma_60 = close.rolling(60).mean()
        g["sma_5_ratio"] = close / sma_5 - 1.0
        g["sma_20_ratio"] = close / sma_20 - 1.0
        g["sma_60_ratio"] = close / sma_60 - 1.0

        g["rsi_14"] = _compute_rsi(close, window=14)
        vol_sma_20 = vol.rolling(20).mean()
        g["vol_ratio_20d"] = vol / vol_sma_20
        g["volatility_20d"] = g["ret_1d"].rolling(20).std() * np.sqrt(252)

        # Forward returns (labels only, never used as features)
        g["fwd_ret_1d"] = close.shift(-1) / close - 1.0
        g["fwd_ret_5d"] = close.shift(-5) / close - 1.0
        g["target_next_day_up"] = (g["fwd_ret_1d"] > 0).astype(float)
        g.loc[g["fwd_ret_1d"].isna(), "target_next_day_up"] = np.nan

        stock_frames.append(g)

    if not stock_frames:
        return pd.DataFrame()

    features_df = pd.concat(stock_frames, ignore_index=True)
    features_df = features_df.merge(bench, on="date", how="left")
    features_df["target_5d_outperform"] = (
        features_df["fwd_ret_5d"] > features_df["bench_fwd_ret_5d"]
    ).astype(float)
    features_df.loc[
        features_df["fwd_ret_5d"].isna() | features_df["bench_fwd_ret_5d"].isna(),
        "target_5d_outperform",
    ] = np.nan

    # Merge cross-sectional fundamental features
    if not summary_metrics_df.empty:
        avail_fund = [c for c in FUNDAMENTAL_FEATURES if c in summary_metrics_df.columns]
        fund_cols = ["ticker", "name", "region", "category"] + avail_fund
        fund_cols = [c for c in fund_cols if c in summary_metrics_df.columns]
        features_df = features_df.merge(
            summary_metrics_df[fund_cols].drop_duplicates("ticker"),
            on="ticker",
            how="inner",
        )

    return features_df.sort_values(["date", "ticker"]).reset_index(drop=True)


@dataclass
class ClassificationResult:
    """Structured output for out-of-sample direction/alpha classification."""

    metrics_table: pd.DataFrame
    confusion_matrices: Dict[str, np.ndarray]
    feature_importance: pd.DataFrame
    backtest_df: pd.DataFrame
    latest_signals: pd.DataFrame
    train_size: int
    test_size: int
    split_date: str


def run_direction_classifier(
    feature_df: pd.DataFrame,
    target_col: str = "target_next_day_up",
    ticker_filter: Optional[str] = None,
    include_fundamentals: bool = True,
    train_ratio: float = 0.75,
) -> ClassificationResult:
    """Train & evaluate multiple classifiers using a strict chronological split."""
    df = feature_df.copy()
    if ticker_filter and ticker_filter != "All Peers (Pooled)":
        df = df[df["ticker"] == ticker_filter].copy()

    # Keep rows with valid technical warm-up (drop first 60d where sma_60 is NaN)
    df = df.dropna(subset=["sma_60_ratio"]).copy()

    # Separate latest unlabeled row(s) for live signal inference
    latest_date = df["date"].max()
    latest_rows = df[df["date"] == latest_date].copy()

    labeled_df = df.dropna(subset=[target_col]).sort_values("date").reset_index(drop=True)
    unique_dates = np.sort(labeled_df["date"].unique())
    if len(unique_dates) < 40:
        raise ValueError("Insufficient historical trading days (need >= 40) for chronological split.")

    split_idx = int(len(unique_dates) * train_ratio)
    split_date = pd.Timestamp(unique_dates[split_idx])

    train_df = labeled_df[labeled_df["date"] < split_date].copy()
    test_df = labeled_df[labeled_df["date"] >= split_date].copy()

    feature_cols = list(TECHNICAL_FEATURES)
    if include_fundamentals and (not ticker_filter or ticker_filter == "All Peers (Pooled)"):
        feature_cols += [c for c in FUNDAMENTAL_FEATURES if c in labeled_df.columns]

    X_train = train_df[feature_cols]
    y_train = train_df[target_col].astype(int)
    X_test = test_df[feature_cols]
    y_test = test_df[target_col].astype(int)

    models = {
        "Majority Baseline": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("clf", DummyClassifier(strategy="most_frequent")),
            ]
        ),
        "Logistic Regression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=42)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=5,
                        min_samples_leaf=10,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Gradient Boosting": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_depth=4,
                        min_samples_leaf=15,
                        learning_rate=0.05,
                        max_iter=150,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }

    eval_rows: List[Dict[str, float | str]] = []
    conf_matrices: Dict[str, np.ndarray] = {}
    fitted_models: Dict[str, Pipeline] = {}

    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        fitted_models[name] = pipe
        y_pred = pipe.predict(X_test)
        y_prob = (
            pipe.predict_proba(X_test)[:, 1]
            if hasattr(pipe, "predict_proba")
            else y_pred.astype(float)
        )
        try:
            auc = roc_auc_score(y_test, y_prob)
        except ValueError:
            auc = 0.5

        eval_rows.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_test, y_pred),
                "F1-Score": f1_score(y_test, y_pred, zero_division=0),
                "Precision": precision_score(y_test, y_pred, zero_division=0),
                "Recall": recall_score(y_test, y_pred, zero_division=0),
                "ROC-AUC": auc,
            }
        )
        conf_matrices[name] = confusion_matrix(y_test, y_pred, labels=[0, 1])

    metrics_table = pd.DataFrame(eval_rows).sort_values("ROC-AUC", ascending=False).reset_index(drop=True)

    # Feature importance from Random Forest
    rf_clf = fitted_models["Random Forest"].named_steps["clf"]
    feat_imp = (
        pd.DataFrame({"feature": feature_cols, "importance": rf_clf.feature_importances_})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    # Out-of-sample Backtest on Test Period (1-day horizon proxy)
    best_model_name = metrics_table.iloc[0]["Model"]
    if best_model_name == "Majority Baseline" and len(metrics_table) > 1:
        best_model_name = metrics_table.iloc[1]["Model"]
    best_pipe = fitted_models[best_model_name]

    bt = test_df[["date", "ticker", "fwd_ret_1d"]].copy()
    bt["pred_signal"] = best_pipe.predict(X_test)
    bt["strategy_ret"] = np.where(bt["pred_signal"] == 1, bt["fwd_ret_1d"], 0.0)
    daily_bt = (
        bt.groupby("date")[["fwd_ret_1d", "strategy_ret"]]
        .mean()
        .sort_index()
        .reset_index()
    )
    daily_bt["Buy & Hold"] = (1.0 + daily_bt["fwd_ret_1d"].fillna(0)).cumprod()
    daily_bt[f"ML Strategy ({best_model_name})"] = (
        1.0 + daily_bt["strategy_ret"].fillna(0)
    ).cumprod()

    # Latest Live Signal Inference
    latest_signals = pd.DataFrame()
    if not latest_rows.empty:
        X_live = latest_rows[feature_cols]
        live_probs = best_pipe.predict_proba(X_live)[:, 1]
        latest_signals = latest_rows[["ticker", "name", "date", "close", "rsi_14", "ret_5d"]].copy()
        latest_signals["prob_positive"] = live_probs
        latest_signals["signal"] = np.where(live_probs >= 0.5, "Bullish / Outperform", "Bearish / Underperform")
        latest_signals = latest_signals.sort_values("prob_positive", ascending=False).reset_index(drop=True)

    return ClassificationResult(
        metrics_table=metrics_table,
        confusion_matrices=conf_matrices,
        feature_importance=feat_imp,
        backtest_df=daily_bt,
        latest_signals=latest_signals,
        train_size=len(train_df),
        test_size=len(test_df),
        split_date=split_date.strftime("%Y-%m-%d"),
    )


def run_peer_clustering(
    df: pd.DataFrame,
    n_clusters: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Tuple[float, float]]:
    """Unsupervised K-Means + PCA peer clustering on standardized financial ratios."""
    cluster_features = [c for c in FUNDAMENTAL_FEATURES if c in df.columns]
    work = df.dropna(subset=["ebitda_margin"]).copy()
    if len(work) < 4:
        raise ValueError("Need at least 4 peers for clustering.")

    X_raw = work[cluster_features]
    prep = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    X_scaled = prep.fit_transform(X_raw)

    # Evaluate Silhouette Score across k
    max_k = min(5, len(work) - 1)
    sil_rows: List[Dict[str, float]] = []
    best_k = 3 if max_k >= 3 else 2
    best_sil = -1.0

    for k in range(2, max_k + 1):
        km = KMeans(n_clusters=k, n_init=20, random_state=42)
        labels = km.fit_predict(X_scaled)
        score = float(silhouette_score(X_scaled, labels))
        sil_rows.append({"k": k, "silhouette_score": score})
        if score > best_sil:
            best_sil = score
            best_k = k

    chosen_k = n_clusters or best_k
    final_km = KMeans(n_clusters=chosen_k, n_init=20, random_state=42)
    work["cluster"] = [f"Cluster {c + 1}" for c in final_km.fit_predict(X_scaled)]

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    work["pca_1"] = coords[:, 0]
    work["pca_2"] = coords[:, 1]
    explained = (float(pca.explained_variance_ratio_[0]), float(pca.explained_variance_ratio_[1]))

    return work, pd.DataFrame(sil_rows), explained


def run_valuation_regression(
    df: pd.DataFrame,
    target_multiple: str = "ev_to_sales",
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Leave-One-Out Cross-Validated fundamental regression for fair multiple estimation."""
    reg_features = ["ebitda_margin", "rd_intensity", "roic"]
    avail_feats = [c for c in reg_features if c in df.columns]
    work = df.dropna(subset=[target_multiple] + avail_feats[:1]).copy()
    if len(work) < 5:
        raise ValueError("Need at least 5 peers with valid multiples for LOOCV regression.")

    X = work[avail_feats]
    y = work[target_multiple].astype(float).values

    loo = LeaveOneOut()
    ridge_preds = np.zeros(len(work))
    rf_preds = np.zeros(len(work))

    for train_idx, test_idx in loo.split(X):
        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_tr = y[train_idx]

        ridge = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("reg", Ridge(alpha=5.0)),
            ]
        )
        ridge.fit(X_tr, y_tr)
        ridge_preds[test_idx] = ridge.predict(X_te)

        rf = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("reg", RandomForestRegressor(n_estimators=100, max_depth=3, random_state=42)),
            ]
        )
        rf.fit(X_tr, y_tr)
        rf_preds[test_idx] = rf.predict(X_te)

    work["actual_multiple"] = y
    work["predicted_ridge"] = np.clip(ridge_preds, 0.1, None)
    work["predicted_rf"] = np.clip(rf_preds, 0.1, None)
    work["valuation_gap_pct"] = (work["predicted_ridge"] / work["actual_multiple"] - 1.0) * 100.0

    metrics = {
        "ridge_loocv_mae": float(mean_absolute_error(y, ridge_preds)),
        "ridge_loocv_r2": float(r2_score(y, ridge_preds)),
        "rf_loocv_mae": float(mean_absolute_error(y, rf_preds)),
        "rf_loocv_r2": float(r2_score(y, rf_preds)),
    }
    return work.sort_values("valuation_gap_pct", ascending=False), metrics
