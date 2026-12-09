"""Global ML & Foundation Models for CS Topic-Share Forecasting (All 292 Topics).

Implemented model families (7 models, reusable across Tiers 1–3):
  1. Random Forest     (`tune_random_forest`, `fit_predict_rf`, `plot_rf_tuning`)
  2. XGBoost           (`tune_xgboost`, `fit_predict_xgb`, `plot_xgb_tuning`)
  3. LightGBM          (`tune_lightgbm`, `fit_predict_lgb`, `plot_lgb_tuning`)
  4. Pooled HuberRidge (`tune_huber_ridge`, `fit_predict_huber`, `extract_huber_raw_coefs`, `plot_huber_tuning`)
  5. TabPFN v2         (`evaluate_tabpfn_cv`, `fit_predict_tabpfn`) — zero-shot tabular FM (median)
  6. Chronos-3 Base    (`run_chronos3_evaluation`) — zero-shot time-series FM (median + cross-learning)
  7. TiDE              (`tune_and_evaluate_tide`, `plot_tide_tuning`) — PyTorch ResBlock + linear skip highway
  8. Diagnostics       (`compute_cross_model_permutation_importance`) — post-hoc model-agnostic permutation ΔMASE
  9. Tier 3 Residuals  (`generate_causal_oof_predictions`, `fit_predict_stage2_huber_ridge`, `fit_predict_stage2_nonlinear`) — 2-stage OOF residual models

Standard locked-in protocol:
  - Training objective : Unweighted L1 / MAE (trees & TiDE), Huber + Ridge (linear), predictive median (FMs)
  - CV selection       : Strictly causal temporal backtesting Validation Mean MASE (tie-breaker: Median MASE)
  - Post-processing    : Simplex coherence (`clip >= 0`, divide by cross-topic sum) applied inside CV & test
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Sequence

# Configure workspace model/data cache directories BEFORE importing tabpfn / chronos
# so local checkpoints load offline without writing to user-home folders.
_CACHE_ROOT = Path(__file__).resolve().parents[2] / ".cache"
os.environ.setdefault("SKRUB_DATA_DIRECTORY", str(_CACHE_ROOT / "skrub"))
os.environ.setdefault("HF_HOME", str(_CACHE_ROOT / "hf"))
os.environ.setdefault("TABPFN_MODEL_CACHE_DIR", str(_CACHE_ROOT / "tabpfn"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from chronos import BaseChronosPipeline
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tabpfn import TabPFNRegressor
from tabpfn.constants import ModelVersion
from xgboost import XGBRegressor

from src.ml_pipeline import (
    CV_FOLD_SPECS,
    WINDOWS,
    build_temporal_cv_folds,
    compute_causal_topic_scales,
    compute_test_origin_scales,
    evaluate_predictions,
    get_regime_configs,
    normalize_simplex_array,
    val_topic_metrics,
)


def _agg_fold_scores(fold_dicts: list[dict[str, float]]) -> dict[str, float]:
    keys = ("mase_mean", "mase_median", "mape_median", "mape_mean", "rmse_mean")
    return {f"val_{k}": float(np.mean([d[k] for d in fold_dicts])) for k in keys}


# =============================================================================
# 1. Random Forest (Unweighted L1 / MAE + CV Mean MASE)
# =============================================================================
def tune_random_forest(
    cv_folds: dict,
    n_est_grid: Sequence[int] = (100, 300),
    max_depth_grid: Sequence[int | None] = (4, 8, 14, None),
    max_feat_grid: Sequence[int | float | str] = (1, 2, 3),
    min_samples_leaf: int = 5,
    feature_set: str = "ts_only",
) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Tune L1 RandomForestRegressor via strictly temporal backtesting CV (selecting on Mean MASE)."""
    n_est_sorted = sorted(int(n) for n in n_est_grid)
    cv_rows = []
    best_params: dict[str, dict] = {}
    eval_windows = list(cv_folds.keys())

    for rname in eval_windows:
        folds = cv_folds[rname]
        for depth in max_depth_grid:
            for max_f in max_feat_grid:
                fold_scores = {n: [] for n in n_est_sorted}
                for fold_h in folds:
                    fold_buf = {n: ([], [], [], []) for n in n_est_sorted}
                    for h, fdata in fold_h.items():
                        X_tr, y_tr = fdata["X_tr"], fdata["y_tr"]
                        X_va, y_va, tk_va, s_va = fdata["X_va"], fdata["y_va"], fdata["tk_va"], fdata["s_va"]

                        rf = RandomForestRegressor(
                            n_estimators=n_est_sorted[0],
                            criterion="absolute_error",
                            max_depth=depth,
                            max_features=max_f,
                            min_samples_leaf=min_samples_leaf,
                            warm_start=True,
                            random_state=42 + h,
                            n_jobs=-1,
                        )
                        for n_est in n_est_sorted:
                            rf.set_params(n_estimators=n_est)
                            rf.fit(X_tr, y_tr)
                            yh = np.clip(rf.predict(X_va), 0.0, 1.0)
                            fold_buf[n_est][0].append(y_va)
                            fold_buf[n_est][1].append(yh)
                            fold_buf[n_est][2].append(tk_va)
                            fold_buf[n_est][3].append(s_va)

                    for n_est in n_est_sorted:
                        fold_scores[n_est].append(
                            val_topic_metrics(
                                np.concatenate(fold_buf[n_est][0]),
                                np.concatenate(fold_buf[n_est][1]),
                                np.concatenate(fold_buf[n_est][2]),
                                np.concatenate(fold_buf[n_est][3]),
                            )
                        )

                for n_est in n_est_sorted:
                    row = {
                        "feature_set": feature_set,
                        "window": rname,
                        "n_estimators": n_est,
                        "max_depth": "None" if depth is None else str(depth),
                        "max_depth_val": depth,
                        "max_features": str(max_f),
                        "max_features_raw": max_f,
                    }
                    row.update(_agg_fold_scores(fold_scores[n_est]))
                    cv_rows.append(row)

    cv_df = pd.DataFrame(cv_rows)
    for rname in eval_windows:
        top = cv_df[cv_df["window"] == rname].sort_values(["val_mase_mean", "val_mase_median"]).iloc[0]
        mf_raw = top["max_features_raw"]
        if isinstance(mf_raw, (np.integer, int)):
            mf_raw = int(mf_raw)
        elif isinstance(mf_raw, (np.floating, float)):
            mf_raw = float(mf_raw)
        best_params[rname] = {
            "n_estimators": int(top["n_estimators"]),
            "criterion": "absolute_error",
            "max_depth": None if pd.isna(top["max_depth_val"]) else int(top["max_depth_val"]),
            "max_features": mf_raw,
            "min_samples_leaf": min_samples_leaf,
        }
    return cv_df.drop(columns=["max_features_raw"]), best_params


def fit_predict_rf(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    params: dict,
    h: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit L1 RandomForestRegressor for horizon h and return `(y_hat, feature_importances)`."""
    rf = RandomForestRegressor(**params, random_state=42 + h, n_jobs=-1)
    rf.fit(X_tr, y_tr)
    return rf.predict(X_te), rf.feature_importances_


def plot_rf_tuning(
    cv_df: pd.DataFrame,
    best_params: dict[str, dict],
    save_path: Path,
    title: str = "Random Forest (L1) — Temporal Backtesting CV Tuning (Mean MASE)",
) -> Path:
    """Plot Validation Mean MASE vs. max_depth and max_features at each regime's best n_estimators."""
    fig, axes = plt.subplots(1, len(WINDOWS), figsize=(15.5, 4.5), constrained_layout=True)
    depth_order = list(dict.fromkeys(cv_df["max_depth"].tolist()))
    mf_vals = list(dict.fromkeys(cv_df["max_features"].tolist()))
    styles = [("o-", "#1f77b4"), ("s--", "#ff7f0e"), ("^:", "#2ca02c"), ("d-.", "#9467bd")]

    for ax, rname in zip(axes, WINDOWS):
        best_n = best_params[rname]["n_estimators"]
        sub_cv = cv_df[(cv_df["window"] == rname) & (cv_df["n_estimators"] == best_n)]
        for i, mf_str in enumerate(mf_vals):
            style, col = styles[i % len(styles)]
            s = sub_cv[sub_cv["max_features"] == mf_str].set_index("max_depth").reindex(depth_order)
            ax.plot(range(len(depth_order)), s["val_mase_mean"], style, color=col, linewidth=1.8, markersize=6, label=f"max_features={mf_str}")
        best_d_str = "None" if best_params[rname]["max_depth"] is None else str(best_params[rname]["max_depth"])
        best_val = cv_df[cv_df["window"] == rname].sort_values(["val_mase_mean", "val_mase_median"]).iloc[0]["val_mase_mean"]
        ax.scatter([depth_order.index(best_d_str)], [best_val], s=140, facecolors="none", edgecolors="#d62728", linewidths=2.2, zorder=5, label="Selected")
        ax.set_xticks(range(len(depth_order)))
        ax.set_xticklabels(depth_order)
        ax.set_xlabel("max_depth")
        ax.set_ylabel("Validation Mean MASE")
        ax.set_title(f"{rname.capitalize()} (best n_est={best_n})\nBest CV Mean MASE = {best_val:.3f}", fontsize=10.5, fontweight="bold")
        ax.grid(alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].legend(fontsize=8.2, frameon=False)
    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


# =============================================================================
# 2. XGBoost (Unweighted L1 / MAE + CV Mean MASE)
# =============================================================================
def tune_xgboost(
    cv_folds: dict,
    n_est_grid: Sequence[int] = (50, 100, 200, 400),
    lr_grid: Sequence[float] = (0.03, 0.07, 0.15),
    max_depth_grid: Sequence[int] = (2, 3, 5, 8),
    subsample_grid: Sequence[float] = (0.8, 1.0),
    colsample_grid: Sequence[float] = (0.7, 1.0),
    min_child_weight: float = 5.0,
    reg_lambda: float = 1.0,
    target_scale: float = 1000.0,
    feature_set: str = "ts_only",
) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Tune L1 XGBRegressor via strictly temporal backtesting CV (selecting on Mean MASE).

    Uses exact linear unit scaling (`y * target_scale`, predictions `/ target_scale`)
    to prevent XGBoost's C++ float32 precision underflow on tiny topic shares (`O(1e-4)`).
    """
    n_est_sorted = sorted(int(n) for n in n_est_grid)
    max_n = n_est_sorted[-1]
    cv_rows = []
    best_params: dict[str, dict] = {}

    for rname in WINDOWS:
        folds = cv_folds[rname]
        for lr in lr_grid:
            for depth in max_depth_grid:
                for sub in subsample_grid:
                    for col in colsample_grid:
                        fold_scores = {n: [] for n in n_est_sorted}
                        for fold_h in folds:
                            fold_buf = {n: ([], [], [], []) for n in n_est_sorted}
                            for h, fdata in fold_h.items():
                                X_tr, y_tr = fdata["X_tr"], fdata["y_tr"]
                                X_va, y_va, tk_va, s_va = fdata["X_va"], fdata["y_va"], fdata["tk_va"], fdata["s_va"]

                                xgb = XGBRegressor(
                                    n_estimators=max_n,
                                    learning_rate=lr,
                                    max_depth=depth,
                                    subsample=sub,
                                    colsample_bytree=col,
                                    min_child_weight=min_child_weight,
                                    reg_lambda=reg_lambda,
                                    reg_alpha=0.0,
                                    gamma=0.0,
                                    objective="reg:absoluteerror",
                                    tree_method="hist",
                                    random_state=42 + h,
                                    n_jobs=4,
                                )
                                xgb.fit(X_tr, y_tr * target_scale)
                                for n_est in n_est_sorted:
                                    yh = np.clip(xgb.predict(X_va, iteration_range=(0, n_est)) / target_scale, 0.0, 1.0)
                                    fold_buf[n_est][0].append(y_va)
                                    fold_buf[n_est][1].append(yh)
                                    fold_buf[n_est][2].append(tk_va)
                                    fold_buf[n_est][3].append(s_va)

                            for n_est in n_est_sorted:
                                fold_scores[n_est].append(
                                    val_topic_metrics(
                                        np.concatenate(fold_buf[n_est][0]),
                                        np.concatenate(fold_buf[n_est][1]),
                                        np.concatenate(fold_buf[n_est][2]),
                                        np.concatenate(fold_buf[n_est][3]),
                                    )
                                )

                        for n_est in n_est_sorted:
                            row = {
                                "feature_set": feature_set,
                                "window": rname,
                                "n_estimators": n_est,
                                "learning_rate": float(lr),
                                "max_depth": int(depth),
                                "subsample": float(sub),
                                "colsample_bytree": float(col),
                            }
                            row.update(_agg_fold_scores(fold_scores[n_est]))
                            cv_rows.append(row)

    cv_df = pd.DataFrame(cv_rows)
    for rname in WINDOWS:
        top = cv_df[cv_df["window"] == rname].sort_values(["val_mase_mean", "val_mase_median"]).iloc[0]
        best_params[rname] = {
            "n_estimators": int(top["n_estimators"]),
            "learning_rate": float(top["learning_rate"]),
            "max_depth": int(top["max_depth"]),
            "subsample": float(top["subsample"]),
            "colsample_bytree": float(top["colsample_bytree"]),
            "min_child_weight": min_child_weight,
            "reg_lambda": reg_lambda,
            "reg_alpha": 0.0,
            "gamma": 0.0,
            "objective": "reg:absoluteerror",
            "tree_method": "hist",
            "_target_scale": target_scale,
        }
    return cv_df, best_params


def fit_predict_xgb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    params: dict,
    h: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit L1 XGBRegressor for horizon h (with exact linear unit scaling) and return `(y_hat, feature_importances)`."""
    fit_params = dict(params)
    target_scale = float(fit_params.pop("_target_scale", 1000.0))
    xgb = XGBRegressor(**fit_params, random_state=42 + h, n_jobs=4)
    xgb.fit(X_tr, y_tr * target_scale)
    return xgb.predict(X_te) / target_scale, xgb.feature_importances_


def plot_xgb_tuning(
    cv_df: pd.DataFrame,
    best_params: dict[str, dict],
    save_path: Path,
    title: str = "XGBoost (L1) — Temporal Backtesting CV Tuning (Mean MASE)",
) -> Path:
    """Plot Validation Mean MASE vs. max_depth and learning_rate at each regime's best (n_est, subsample, colsample)."""
    fig, axes = plt.subplots(1, len(WINDOWS), figsize=(15.5, 4.5), constrained_layout=True)
    depth_order = sorted(cv_df["max_depth"].unique().tolist())
    lr_vals = sorted(cv_df["learning_rate"].unique().tolist())
    styles = [("o-", "#1f77b4"), ("s--", "#ff7f0e"), ("^:", "#2ca02c"), ("d-.", "#9467bd")]

    for ax, rname in zip(axes, WINDOWS):
        bp = best_params[rname]
        sub_cv = cv_df[
            (cv_df["window"] == rname)
            & (cv_df["n_estimators"] == bp["n_estimators"])
            & (cv_df["subsample"] == bp["subsample"])
            & (cv_df["colsample_bytree"] == bp["colsample_bytree"])
        ]
        for i, lr_val in enumerate(lr_vals):
            style, col = styles[i % len(styles)]
            s = sub_cv[sub_cv["learning_rate"] == lr_val].set_index("max_depth").reindex(depth_order)
            ax.plot(range(len(depth_order)), s["val_mase_mean"], style, color=col, linewidth=1.8, markersize=6, label=f"lr={lr_val}")
        best_val = cv_df[cv_df["window"] == rname].sort_values(["val_mase_mean", "val_mase_median"]).iloc[0]["val_mase_mean"]
        ax.scatter([depth_order.index(bp["max_depth"])], [best_val], s=140, facecolors="none", edgecolors="#d62728", linewidths=2.2, zorder=5, label="Selected")
        ax.set_xticks(range(len(depth_order)))
        ax.set_xticklabels([str(d) for d in depth_order])
        ax.set_xlabel("max_depth")
        ax.set_ylabel("Validation Mean MASE")
        ax.set_title(
            f"{rname.capitalize()} (n={bp['n_estimators']}, sub={bp['subsample']}, col={bp['colsample_bytree']})\n"
            f"Best CV Mean MASE = {best_val:.3f}",
            fontsize=9.8,
            fontweight="bold",
        )
        ax.grid(alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].legend(fontsize=8.2, frameon=False)
    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


# =============================================================================
# 3. LightGBM (Unweighted L1 / MAE + CV Mean MASE)
# =============================================================================
def tune_lightgbm(
    cv_folds: dict,
    n_est_grid: Sequence[int] = (50, 100, 200, 400),
    lr_grid: Sequence[float] = (0.03, 0.07, 0.15),
    num_leaves_grid: Sequence[int] = (4, 8, 15, 31, 63),
    subsample_grid: Sequence[float] = (0.8, 1.0),
    colsample_grid: Sequence[float] = (0.7, 1.0),
    min_child_samples: int = 5,
    reg_lambda: float = 1.0,
    feature_set: str = "ts_only",
) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Tune L1 LGBMRegressor via strictly temporal backtesting CV (selecting on Mean MASE)."""
    n_est_sorted = sorted(int(n) for n in n_est_grid)
    max_n = n_est_sorted[-1]
    cv_rows = []
    best_params: dict[str, dict] = {}

    for rname in WINDOWS:
        folds = cv_folds[rname]
        for lr in lr_grid:
            for n_leaves in num_leaves_grid:
                for sub in subsample_grid:
                    sub_freq = 1 if sub < 1.0 else 0
                    for col in colsample_grid:
                        fold_scores = {n: [] for n in n_est_sorted}
                        for fold_h in folds:
                            fold_buf = {n: ([], [], [], []) for n in n_est_sorted}
                            for h, fdata in fold_h.items():
                                X_tr, y_tr = fdata["X_tr"], fdata["y_tr"]
                                X_va, y_va, tk_va, s_va = fdata["X_va"], fdata["y_va"], fdata["tk_va"], fdata["s_va"]

                                lgb = LGBMRegressor(
                                    n_estimators=max_n,
                                    learning_rate=lr,
                                    num_leaves=n_leaves,
                                    max_depth=-1,
                                    min_child_samples=min_child_samples,
                                    subsample=sub,
                                    subsample_freq=sub_freq,
                                    colsample_bytree=col,
                                    reg_lambda=reg_lambda,
                                    reg_alpha=0.0,
                                    min_split_gain=0.0,
                                    objective="regression_l1",
                                    importance_type="gain",
                                    force_col_wise=True,
                                    random_state=42 + h,
                                    n_jobs=4,
                                    verbose=-1,
                                )
                                lgb.fit(X_tr, y_tr)
                                for n_est in n_est_sorted:
                                    yh = np.clip(lgb.predict(X_va, num_iteration=n_est), 0.0, 1.0)
                                    fold_buf[n_est][0].append(y_va)
                                    fold_buf[n_est][1].append(yh)
                                    fold_buf[n_est][2].append(tk_va)
                                    fold_buf[n_est][3].append(s_va)

                            for n_est in n_est_sorted:
                                fold_scores[n_est].append(
                                    val_topic_metrics(
                                        np.concatenate(fold_buf[n_est][0]),
                                        np.concatenate(fold_buf[n_est][1]),
                                        np.concatenate(fold_buf[n_est][2]),
                                        np.concatenate(fold_buf[n_est][3]),
                                    )
                                )

                        for n_est in n_est_sorted:
                            row = {
                                "feature_set": feature_set,
                                "window": rname,
                                "n_estimators": n_est,
                                "learning_rate": float(lr),
                                "num_leaves": int(n_leaves),
                                "subsample": float(sub),
                                "colsample_bytree": float(col),
                            }
                            row.update(_agg_fold_scores(fold_scores[n_est]))
                            cv_rows.append(row)

    cv_df = pd.DataFrame(cv_rows)
    for rname in WINDOWS:
        top = cv_df[cv_df["window"] == rname].sort_values(["val_mase_mean", "val_mase_median"]).iloc[0]
        sub_val = float(top["subsample"])
        best_params[rname] = {
            "n_estimators": int(top["n_estimators"]),
            "learning_rate": float(top["learning_rate"]),
            "num_leaves": int(top["num_leaves"]),
            "max_depth": -1,
            "min_child_samples": min_child_samples,
            "subsample": sub_val,
            "subsample_freq": 1 if sub_val < 1.0 else 0,
            "colsample_bytree": float(top["colsample_bytree"]),
            "reg_lambda": reg_lambda,
            "reg_alpha": 0.0,
            "min_split_gain": 0.0,
            "objective": "regression_l1",
            "importance_type": "gain",
            "force_col_wise": True,
            "verbose": -1,
        }
    return cv_df, best_params


def fit_predict_lgb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    params: dict,
    h: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit L1 LGBMRegressor for horizon h and return `(y_hat, normalized_gain_importances)`."""
    lgb = LGBMRegressor(**params, random_state=42 + h, n_jobs=4)
    lgb.fit(X_tr, y_tr)
    imp = np.asarray(lgb.feature_importances_, dtype=float)
    imp_sum = imp.sum()
    if imp_sum > 0:
        imp = imp / imp_sum
    return lgb.predict(X_te), imp


def plot_lgb_tuning(
    cv_df: pd.DataFrame,
    best_params: dict[str, dict],
    save_path: Path,
    title: str = "LightGBM (L1) — Temporal Backtesting CV Tuning (Mean MASE)",
) -> Path:
    """Plot Validation Mean MASE vs. num_leaves and learning_rate at each regime's best (n_est, subsample, colsample)."""
    fig, axes = plt.subplots(1, len(WINDOWS), figsize=(15.5, 4.5), constrained_layout=True)
    leaves_order = sorted(cv_df["num_leaves"].unique().tolist())
    lr_vals = sorted(cv_df["learning_rate"].unique().tolist())
    styles = [("o-", "#1f77b4"), ("s--", "#ff7f0e"), ("^:", "#2ca02c"), ("d-.", "#9467bd")]

    for ax, rname in zip(axes, WINDOWS):
        bp = best_params[rname]
        sub_cv = cv_df[
            (cv_df["window"] == rname)
            & (cv_df["n_estimators"] == bp["n_estimators"])
            & (cv_df["subsample"] == bp["subsample"])
            & (cv_df["colsample_bytree"] == bp["colsample_bytree"])
        ]
        for i, lr_val in enumerate(lr_vals):
            style, col = styles[i % len(styles)]
            s = sub_cv[sub_cv["learning_rate"] == lr_val].set_index("num_leaves").reindex(leaves_order)
            ax.plot(range(len(leaves_order)), s["val_mase_mean"], style, color=col, linewidth=1.8, markersize=6, label=f"lr={lr_val}")
        best_val = cv_df[cv_df["window"] == rname].sort_values(["val_mase_mean", "val_mase_median"]).iloc[0]["val_mase_mean"]
        ax.scatter([leaves_order.index(bp["num_leaves"])], [best_val], s=140, facecolors="none", edgecolors="#d62728", linewidths=2.2, zorder=5, label="Selected")
        ax.set_xticks(range(len(leaves_order)))
        ax.set_xticklabels([str(v) for v in leaves_order])
        ax.set_xlabel("num_leaves")
        ax.set_ylabel("Validation Mean MASE")
        ax.set_title(
            f"{rname.capitalize()} (n={bp['n_estimators']}, sub={bp['subsample']}, col={bp['colsample_bytree']})\n"
            f"Best CV Mean MASE = {best_val:.3f}",
            fontsize=9.8,
            fontweight="bold",
        )
        ax.grid(alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].legend(fontsize=8.2, frameon=False)
    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path



# =============================================================================
# 4. Pooled Huber-Ridge (StandardScaler + HuberRegressor, CV Mean MASE)
# =============================================================================
def _build_huber_pipe(epsilon: float, alpha: float, max_iter: int = 500) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("huber", HuberRegressor(epsilon=epsilon, alpha=alpha, max_iter=max_iter)),
    ])


def tune_huber_ridge(
    cv_folds: dict,
    epsilon_grid: Sequence[float] = (1.05, 1.20, 1.35, 1.75, 2.50),
    alpha_grid: Sequence[float] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0),
    max_iter: int = 500,
    target_scale: float = 1000.0,
    feature_set: str = "ts_only",
) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Tune Pooled Huber-Ridge (`StandardScaler + HuberRegressor`) via strictly temporal CV.

    Uses exact linear target scaling (`y * target_scale`, predictions `/ target_scale`)
    so Ridge penalty `alpha` and L-BFGS tolerances stay well-conditioned on O(1e-3) shares.
    StandardScaler is fit strictly inside every training fold (zero leakage).
    """
    cv_rows = []
    best_params: dict[str, dict] = {}
    eval_windows = list(cv_folds.keys())

    for rname in eval_windows:
        folds = cv_folds[rname]
        for eps in epsilon_grid:
            for alpha in alpha_grid:
                fold_scores = []
                for fold_h in folds:
                    y_trues, y_preds, tks, scales = [], [], [], []
                    for h, fdata in fold_h.items():
                        pipe = _build_huber_pipe(epsilon=float(eps), alpha=float(alpha), max_iter=max_iter)
                        pipe.fit(fdata["X_tr"], fdata["y_tr"] * target_scale)
                        yh = np.clip(pipe.predict(fdata["X_va"]) / target_scale, 0.0, 1.0)
                        y_trues.append(fdata["y_va"])
                        y_preds.append(yh)
                        tks.append(fdata["tk_va"])
                        scales.append(fdata["s_va"])
                    fold_scores.append(
                        val_topic_metrics(
                            np.concatenate(y_trues),
                            np.concatenate(y_preds),
                            np.concatenate(tks),
                            np.concatenate(scales),
                        )
                    )

                row = {
                    "feature_set": feature_set,
                    "window": rname,
                    "epsilon": float(eps),
                    "alpha": float(alpha),
                }
                row.update(_agg_fold_scores(fold_scores))
                cv_rows.append(row)

    cv_df = pd.DataFrame(cv_rows)
    for rname in eval_windows:
        top = cv_df[cv_df["window"] == rname].sort_values(["val_mase_mean", "val_mase_median"]).iloc[0]
        best_params[rname] = {
            "epsilon": float(top["epsilon"]),
            "alpha": float(top["alpha"]),
            "max_iter": max_iter,
            "_target_scale": target_scale,
        }
    return cv_df, best_params


def fit_predict_huber(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    params: dict,
    h: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit Pooled Huber-Ridge for horizon h and return `(y_hat, normalized_abs_std_coefs)`."""
    fit_params = dict(params)
    target_scale = float(fit_params.pop("_target_scale", 1000.0))
    pipe = _build_huber_pipe(**fit_params)
    pipe.fit(X_tr, y_tr * target_scale)
    y_hat = pipe.predict(X_te) / target_scale
    abs_coef = np.abs(pipe.named_steps["huber"].coef_)
    coef_sum = float(abs_coef.sum())
    imp = abs_coef / coef_sum if coef_sum > 0 else np.zeros_like(abs_coef)
    return y_hat, imp


def extract_huber_raw_coefs(
    panel: pd.DataFrame,
    feature_cols: list[str],
    best_params_by_regime: dict[str, dict],
    horizon: int = 3,
) -> pd.DataFrame:
    """Return learned raw-unit linear weights & intercept per (regime, h) for interpretability."""
    rows = []
    feat_ok = panel[feature_cols].notna().all(axis=1)
    for rname, _, global_cutoff in get_regime_configs(panel, windows=list(best_params_by_regime.keys())):
        fit_params = dict(best_params_by_regime[rname])
        target_scale = float(fit_params.pop("_target_scale", 1000.0))
        for h in range(1, horizon + 1):
            tr = panel[(panel[f"target_year_{h}"] <= global_cutoff) & feat_ok & panel[f"y_t_plus_{h}"].notna()]
            pipe = _build_huber_pipe(**fit_params)
            pipe.fit(tr[feature_cols].to_numpy(dtype=float), tr[f"y_t_plus_{h}"].to_numpy(dtype=float) * target_scale)
            scaler = pipe.named_steps["scaler"]
            huber = pipe.named_steps["huber"]
            # Convert standardized coefficients back to raw share units
            raw_w = (huber.coef_ / scaler.scale_) / target_scale
            raw_b = (huber.intercept_ - float(np.dot(huber.coef_, scaler.mean_ / scaler.scale_))) / target_scale
            row = {"window": rname, "h": h, "intercept": float(raw_b)}
            for col_name, w_val in zip(feature_cols, raw_w):
                row[col_name] = float(w_val)
            row["sum_lag_w"] = float(sum(w for c, w in zip(feature_cols, raw_w) if c.startswith("y_lag")))
            rows.append(row)
    return pd.DataFrame(rows)


def plot_huber_tuning(
    cv_df: pd.DataFrame,
    best_params: dict[str, dict],
    save_path: Path,
    title: str = "Pooled Huber-Ridge — Temporal Backtesting CV Tuning (Mean MASE)",
) -> Path:
    """Plot Validation Mean MASE vs. log10(alpha) across epsilon values for each regime."""
    fig, axes = plt.subplots(1, len(WINDOWS), figsize=(15.5, 4.5), constrained_layout=True)
    alpha_order = sorted(cv_df["alpha"].unique().tolist())
    eps_vals = sorted(cv_df["epsilon"].unique().tolist())
    styles = [("o-", "#1f77b4"), ("s--", "#ff7f0e"), ("^:", "#2ca02c"), ("d-.", "#9467bd"), ("v-", "#8c564b")]

    for ax, rname in zip(axes, WINDOWS):
        bp = best_params[rname]
        sub_cv = cv_df[cv_df["window"] == rname]
        for i, eps_val in enumerate(eps_vals):
            style, col = styles[i % len(styles)]
            s = sub_cv[sub_cv["epsilon"] == eps_val].set_index("alpha").reindex(alpha_order)
            ax.plot(range(len(alpha_order)), s["val_mase_mean"], style, color=col, linewidth=1.8, markersize=5.5, label=f"eps={eps_val}")
        best_val = sub_cv.sort_values(["val_mase_mean", "val_mase_median"]).iloc[0]["val_mase_mean"]
        ax.scatter([alpha_order.index(bp["alpha"])], [best_val], s=140, facecolors="none", edgecolors="#d62728", linewidths=2.2, zorder=5, label="Selected")
        ax.set_xticks(range(len(alpha_order)))
        ax.set_xticklabels([f"{a:g}" for a in alpha_order], fontsize=8.5)
        ax.set_xlabel("Ridge alpha (L2 penalty)")
        ax.set_ylabel("Validation Mean MASE")
        ax.set_title(
            f"{rname.capitalize()} (eps={bp['epsilon']}, alpha={bp['alpha']:g})\n"
            f"Best CV Mean MASE = {best_val:.3f}",
            fontsize=10.0,
            fontweight="bold",
        )
        ax.grid(alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].legend(fontsize=8.0, frameon=False)
    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path



# =============================================================================
# 5. TabPFN v2 (Zero-Shot Tabular Foundation Model, Predictive Median)
# =============================================================================
def _make_tabpfn_regressor(params: dict, h: int) -> TabPFNRegressor:
    """Instantiate TabPFN v2 Regressor cleanly on GPU (if available) or CPU."""
    device = params.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    n_estimators = int(params.get("n_estimators", 8))
    return TabPFNRegressor.create_default_for_version(
        ModelVersion.V2,
        device=device,
        n_estimators=n_estimators,
        random_state=42 + h,
    )


def evaluate_tabpfn_cv(
    cv_folds: dict,
    n_estimators: int = 8,
    output_type: str = "median",
    device: str | None = None,
    feature_set: str = "ts_only",
) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Evaluate zero-shot TabPFN v2 on `TEMPORAL_CV_FOLDS` for apples-to-apples CV MASE reporting."""
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    params = {"n_estimators": n_estimators, "output_type": output_type, "device": dev}
    cv_rows = []
    best_params: dict[str, dict] = {}
    eval_windows = list(cv_folds.keys())

    for rname in eval_windows:
        fold_scores = []
        for fold_h in cv_folds[rname]:
            y_trues, y_preds, tks, scales = [], [], [], []
            for h, fdata in fold_h.items():
                reg = _make_tabpfn_regressor(params, h)
                reg.fit(fdata["X_tr"], fdata["y_tr"])
                yh = np.clip(reg.predict(fdata["X_va"], output_type=output_type), 0.0, 1.0)
                y_trues.append(fdata["y_va"])
                y_preds.append(yh)
                tks.append(fdata["tk_va"])
                scales.append(fdata["s_va"])
                if dev == "cuda":
                    del reg
                    torch.cuda.empty_cache()
            fold_scores.append(
                val_topic_metrics(
                    np.concatenate(y_trues),
                    np.concatenate(y_preds),
                    np.concatenate(tks),
                    np.concatenate(scales),
                )
            )

        row = {
            "feature_set": feature_set,
            "window": rname,
            "model_version": "V2",
            "n_estimators": n_estimators,
            "output_type": output_type,
        }
        row.update(_agg_fold_scores(fold_scores))
        cv_rows.append(row)
        best_params[rname] = dict(params)

    return pd.DataFrame(cv_rows), best_params


def fit_predict_tabpfn(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    params: dict,
    h: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit/condition zero-shot TabPFN v2 for horizon h and return `(y_hat_median, nan_importances)`."""
    output_type = params.get("output_type", "median")
    reg = _make_tabpfn_regressor(params, h)
    reg.fit(X_tr, y_tr)
    y_hat = np.asarray(reg.predict(X_te, output_type=output_type), dtype=float)
    if params.get("device", "cuda") == "cuda" and torch.cuda.is_available():
        del reg
        torch.cuda.empty_cache()
    return y_hat, np.full(X_tr.shape[1], np.nan, dtype=float)



# =============================================================================
# 6. Chronos-3 (Zero-Shot Time-Series Foundation Model, Median + Group Attention)
# =============================================================================
def _load_chronos3_pipeline(
    model_id: str = "amazon/chronos-3-base",
    device: str | None = None,
    local_files_only: bool = True,
):
    """Load Chronos-3 pipeline from workspace `.cache/hf` (falling back to Hub if needed)."""
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    try:
        return BaseChronosPipeline.from_pretrained(
            model_id,
            device_map=dev,
            dtype=torch.float32,
            local_files_only=local_files_only,
        )
    except Exception:
        return BaseChronosPipeline.from_pretrained(
            model_id,
            device_map=dev,
            dtype=torch.float32,
        )


def _chronos3_predict_batch(
    pipe,
    ctx_df: pd.DataFrame,
    prediction_length: int,
    covariate_cols: list[str] | None = None,
    cross_learning: bool = True,
    batch_size: int | None = None,
) -> pd.DataFrame:
    """Run Chronos-3 `predict_df` on a strictly causal context slice, returning median (`0.5`) predictions."""
    cols = ["topic_key", "ts", "share"] + (list(covariate_cols) if covariate_cols else [])
    df_in = ctx_df[cols].copy()
    eff_batch_size = batch_size if batch_size is not None else max(292, df_in["topic_key"].nunique())
    pred_df = pipe.predict_df(
        df_in,
        id_column="topic_key",
        timestamp_column="ts",
        target="share",
        prediction_length=prediction_length,
        quantile_levels=[0.5],
        cross_learning=cross_learning,
        batch_size=eff_batch_size,
    )
    pred_df = pred_df.sort_values(["topic_key", "ts"]).copy()
    pred_df["h"] = pred_df.groupby("topic_key").cumcount() + 1
    pred_df["y_pred"] = np.clip(pred_df["0.5"].to_numpy(dtype=float), 0.0, 1.0)
    return pred_df[["topic_key", "h", "y_pred"]]


def run_chronos3_evaluation(
    panel: pd.DataFrame,
    model_id: str = "amazon/chronos-3-base",
    model_name: str = "Chronos3_Base",
    covariate_cols: list[str] | None = None,
    cross_learning: bool = True,
    batch_size: int | None = None,
    feature_set: str = "ts_only",
    horizon: int = 3,
    test_scales: dict[tuple[str, str], float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate zero-shot Chronos-3 on both causal CV folds and untouched test regimes.

    Uses full active series history up to each origin year (zero manual standardization;
    Chronos-3 applies built-in instance normalization). In Tiers 2 and 3, passing
    `covariate_cols` feeds past-only publication/company features natively into Chronos-3.
    """
    pipe = _load_chronos3_pipeline(model_id=model_id)
    work = panel.sort_values(["topic_key", "year"]).copy()
    work["ts"] = pd.to_datetime(work["year"].astype(str) + "-01-01")
    if test_scales is None:
        test_scales = compute_test_origin_scales(panel)

    # 1) Causal Temporal CV diagnostic scores (exact same origins & horizons as CV_FOLD_SPECS)
    cv_rows = []
    for rname in WINDOWS:
        fold_scores = []
        for vo, horizons in CV_FOLD_SPECS[rname]:
            scale_map = compute_causal_topic_scales(panel, cutoff_year=vo)
            max_h = max(horizons)
            va_topics = panel[(panel["year"] == vo) & panel[f"y_t_plus_{max_h}"].notna()]["topic_key"].unique()
            ctx = work[(work["topic_key"].isin(va_topics)) & (work["year"] <= vo)]
            preds = _chronos3_predict_batch(
                pipe, ctx, prediction_length=max_h, covariate_cols=covariate_cols,
                cross_learning=cross_learning, batch_size=batch_size,
            )
            preds = preds[preds["h"].isin(horizons)]
            va_rows = panel[(panel["year"] == vo) & (panel["topic_key"].isin(va_topics))]
            y_trues, y_preds, tks, scales = [], [], [], []
            for h in horizons:
                p_h = preds[preds["h"] == h].set_index("topic_key")["y_pred"]
                t_arr = va_rows["topic_key"].to_numpy()
                y_trues.append(va_rows[f"y_t_plus_{h}"].to_numpy(dtype=float))
                y_preds.append(p_h.reindex(t_arr).to_numpy(dtype=float))
                tks.append(t_arr)
                scales.append(np.array([scale_map[str(tk)] for tk in t_arr], dtype=float))
            fold_scores.append(
                val_topic_metrics(
                    np.concatenate(y_trues),
                    np.concatenate(y_preds),
                    np.concatenate(tks),
                    np.concatenate(scales),
                )
            )
        row = {
            "feature_set": feature_set,
            "window": rname,
            "model_id": model_id,
            "cross_learning": cross_learning,
        }
        row.update(_agg_fold_scores(fold_scores))
        cv_rows.append(row)
    cv_df = pd.DataFrame(cv_rows)

    # 2) Untouched test evaluation grouped strictly by origin_year (zero cross-topic future leakage)
    eval_rows = []
    for rname, test_mask, _ in get_regime_configs(panel):
        test_df = panel[test_mask].copy()
        for origin_yr, grp_te in test_df.groupby("year", sort=True):
            batch_tks = grp_te["topic_key"].unique()
            ctx = work[(work["topic_key"].isin(batch_tks)) & (work["year"] <= int(origin_yr))]
            preds = _chronos3_predict_batch(
                pipe,
                ctx,
                prediction_length=horizon,
                covariate_cols=covariate_cols,
                cross_learning=(cross_learning and len(batch_tks) > 1),
                batch_size=batch_size,
            )
            p_map = preds.set_index(["topic_key", "h"])["y_pred"].to_dict()
            for _, r in grp_te.iterrows():
                tk = r["topic_key"]
                for h in range(1, horizon + 1):
                    eval_rows.append({
                        "feature_set": feature_set,
                        "window": rname,
                        "model": model_name,
                        "unique_id": tk,
                        "topic_name": r["topic_name"],
                        "subfield": r["subfield"],
                        "h": h,
                        "ds": int(r[f"target_year_{h}"]),
                        "y_true": float(r[f"y_t_plus_{h}"]),
                        "y_pred": float(p_map[(tk, h)]),
                    })

    if torch.cuda.is_available():
        del pipe
        torch.cuda.empty_cache()

    eval_df, per_topic, summary_all = evaluate_predictions(
        pd.DataFrame(eval_rows), panel=panel, feature_set=feature_set, test_scales=test_scales
    )
    return cv_df, eval_df, per_topic, summary_all



# =============================================================================
# 7. TiDE (Time-series Dense Encoder — Das et al., 2023, PyTorch L1 + CV MASE)
# =============================================================================
def _build_tide_module(
    n_lags: int,
    n_covs: int,
    horizon: int,
    hidden_dim: int,
    decoder_output_dim: int,
    num_encoder_layers: int,
    num_decoder_layers: int,
    dropout: float,
):
    """Build faithful PyTorch TiDE architecture (ResBlock Encoder/Decoder + Linear Skip Highway).

    Architecture (Das et al., 2023):
      - Optional Feature Projection ResBlock for past covariates (Tiers 2 & 3)
      - Dense Encoder (stack of ResBlocks with LayerNorm + Dropout + linear skip)
      - Dense Decoder -> per-horizon latent vectors (H x decoder_output_dim)
      - Temporal Decoder ResBlock -> nonlinear horizon corrections (H)
      - Global Linear Residual Skip Highway: Linear(n_lags -> H) directly on raw scaled lags
    """
    class ResBlock(nn.Module):
        def __init__(self, in_dim: int, hidden: int, out_dim: int, drop: float):
            super().__init__()
            self.fc1 = nn.Linear(in_dim, hidden)
            self.act = nn.ReLU()
            self.fc2 = nn.Linear(hidden, out_dim)
            self.drop = nn.Dropout(drop)
            self.skip = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
            self.norm = nn.LayerNorm(out_dim) if out_dim > 1 else nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.drop(self.fc2(self.act(self.fc1(x))))
            return self.norm(h + self.skip(x))

    class TiDEModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.n_lags = n_lags
            self.n_covs = n_covs
            self.horizon = horizon
            self.decoder_output_dim = decoder_output_dim

            # Optional past-covariate projection (active in Tier 2 pub_vars & Tier 3 ext_vars)
            if n_covs > 0:
                cov_proj_dim = min(hidden_dim, max(8, n_covs))
                self.cov_proj = ResBlock(n_covs, hidden_dim, cov_proj_dim, dropout)
                enc_in = n_lags + cov_proj_dim
            else:
                self.cov_proj = None
                enc_in = n_lags

            # Dense Encoder
            enc_layers = [ResBlock(enc_in, hidden_dim, hidden_dim, dropout)]
            for _ in range(num_encoder_layers - 1):
                enc_layers.append(ResBlock(hidden_dim, hidden_dim, hidden_dim, dropout))
            self.encoder = nn.Sequential(*enc_layers)

            # Dense Decoder -> (B, H * decoder_output_dim)
            dec_out_total = horizon * decoder_output_dim
            dec_layers = []
            in_d = hidden_dim
            for li in range(num_decoder_layers):
                out_d = dec_out_total if li == num_decoder_layers - 1 else hidden_dim
                dec_layers.append(ResBlock(in_d, hidden_dim, out_d, dropout))
                in_d = out_d
            self.decoder = nn.Sequential(*dec_layers)

            # Temporal Decoder: (B, H, decoder_output_dim) -> (B, H, 1)
            self.temporal_decoder = ResBlock(decoder_output_dim, max(16, decoder_output_dim * 2), 1, dropout)

            # Global Linear Residual Highway directly on scaled raw lags (permille space)
            self.linear_skip = nn.Linear(n_lags, horizon)
            # Initialize linear highway gently near persistence y_lag0 for fast, stable L1 convergence
            with torch.no_grad():
                self.linear_skip.weight.zero_()
                self.linear_skip.weight[:, 0] = 1.0
                self.linear_skip.bias.zero_()

        def forward(self, x_std: torch.Tensor, y_lags_scaled: torch.Tensor) -> torch.Tensor:
            if self.cov_proj is not None:
                lags_std = x_std[:, :self.n_lags]
                covs_std = x_std[:, self.n_lags:]
                enc_in = torch.cat([lags_std, self.cov_proj(covs_std)], dim=-1)
            else:
                enc_in = x_std
            e = self.encoder(enc_in)
            d = self.decoder(e).view(-1, self.horizon, self.decoder_output_dim)
            nl_delta = self.temporal_decoder(d).squeeze(-1)
            return self.linear_skip(y_lags_scaled) + nl_delta

    return TiDEModel()


def _build_joint_tide_tensors(
    panel: pd.DataFrame,
    feature_cols: list[str],
    cutoff_year: int,
    horizon: int = 3,
    target_scale: float = 1000.0,
    drop_na_features: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly causal joint multi-horizon training arrays for TiDE up to `cutoff_year`.

    A row at origin `t` is included if at least `h=1` target is `<= cutoff_year`.
    Per-horizon mask `M[i, h-1] = 1` iff `target_year_h <= cutoff_year` and target is finite,
    so every causal observation across h=1..3 is used with zero future leakage.
    """
    feat_ok = panel[feature_cols].notna().all(axis=1) if drop_na_features else pd.Series(True, index=panel.index)
    any_causal = (panel["target_year_1"] <= cutoff_year) & panel["y_t_plus_1"].notna()
    tr = panel[feat_ok & any_causal]

    X = tr[feature_cols].to_numpy(dtype=np.float32)
    n_lags = sum(1 for c in feature_cols if c.startswith("y_lag"))
    Y_lags = tr[[f"y_lag{k}" for k in range(n_lags)]].to_numpy(dtype=np.float32) * float(target_scale)

    Y = np.zeros((len(tr), horizon), dtype=np.float32)
    M = np.zeros((len(tr), horizon), dtype=np.float32)
    for h in range(1, horizon + 1):
        valid_h = ((tr[f"target_year_{h}"] <= cutoff_year) & tr[f"y_t_plus_{h}"].notna()).to_numpy()
        vals_h = np.nan_to_num(tr[f"y_t_plus_{h}"].to_numpy(dtype=np.float32), nan=0.0) * float(target_scale)
        Y[:, h - 1] = np.where(valid_h, vals_h, 0.0)
        M[:, h - 1] = valid_h.astype(np.float32)
    return X, Y_lags, Y, M


def _train_tide_single(
    X_tr: np.ndarray,
    Y_lags_tr: np.ndarray,
    Y_tr: np.ndarray,
    M_tr: np.ndarray,
    X_ev: np.ndarray,
    Y_lags_ev: np.ndarray,
    *,
    hidden_dim: int,
    dropout: float,
    lr: float,
    weight_decay: float,
    epoch_checkpoints: Sequence[int],
    seed: int = 42,
    batch_size: int = 8192,
    target_scale: float = 1000.0,
    device: str | None = None,
) -> dict[int, np.ndarray]:
    """Train one TiDE model with masked L1 loss and return predictions at each epoch checkpoint."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    np.random.seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    # Fit StandardScaler strictly on X_tr (zero leakage)
    scaler = StandardScaler()
    X_tr_std = scaler.fit_transform(X_tr).astype(np.float32)
    X_ev_std = scaler.transform(X_ev).astype(np.float32)

    n_lags = Y_lags_tr.shape[1]
    n_covs = X_tr.shape[1] - n_lags
    horizon = Y_tr.shape[1]

    model = _build_tide_module(
        n_lags=n_lags,
        n_covs=n_covs,
        horizon=horizon,
        hidden_dim=hidden_dim,
        decoder_output_dim=8,
        num_encoder_layers=2,
        num_decoder_layers=2,
        dropout=dropout,
    ).to(dev)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    max_ep = max(int(e) for e in epoch_checkpoints)
    ckpt_set = {int(e) for e in epoch_checkpoints}
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_ep, eta_min=lr * 0.05)

    t_X = torch.from_numpy(X_tr_std).to(dev)
    t_L = torch.from_numpy(Y_lags_tr).to(dev)
    t_Y = torch.from_numpy(Y_tr).to(dev)
    t_M = torch.from_numpy(M_tr).to(dev)
    t_X_ev = torch.from_numpy(X_ev_std).to(dev)
    t_L_ev = torch.from_numpy(Y_lags_ev).to(dev)

    n_samples = len(X_tr)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    preds_at_ep: dict[int, np.ndarray] = {}

    for ep in range(1, max_ep + 1):
        model.train()
        if n_samples <= batch_size:
            optimizer.zero_grad(set_to_none=True)
            out = model(t_X, t_L)
            loss = (torch.abs(out - t_Y) * t_M).sum() / t_M.sum().clamp_min(1.0)
            loss.backward()
            optimizer.step()
        else:
            perm = torch.randperm(n_samples, generator=gen, device=dev)
            for start in range(0, n_samples, batch_size):
                idx = perm[start : start + batch_size]
                bx, bl, by, bm = t_X[idx], t_L[idx], t_Y[idx], t_M[idx]
                optimizer.zero_grad(set_to_none=True)
                out = model(bx, bl)
                loss = (torch.abs(out - by) * bm).sum() / bm.sum().clamp_min(1.0)
                loss.backward()
                optimizer.step()
        scheduler.step()

        if ep in ckpt_set:
            model.eval()
            with torch.no_grad():
                yh = model(t_X_ev, t_L_ev).detach().cpu().numpy() / float(target_scale)
            preds_at_ep[ep] = np.clip(yh, 0.0, 1.0)

    return preds_at_ep


def tune_and_evaluate_tide(
    panel: pd.DataFrame,
    feature_cols: list[str],
    hidden_grid: Sequence[int] = (32, 64, 128),
    dropout_grid: Sequence[float] = (0.1, 0.3),
    lr_grid: Sequence[float] = (1e-3, 5e-3, 1e-2),
    wd_grid: Sequence[float] = (1e-4, 1e-2),
    epoch_grid: Sequence[int] = (100, 200, 350),
    n_ensemble_seeds: int = 3,
    model_name: str = "TiDE",
    feature_set: str = "ts_only",
    horizon: int = 3,
    target_scale: float = 1000.0,
    test_scales: dict[tuple[str, str], float] | None = None,
    windows: Sequence[str] = WINDOWS,
) -> tuple[pd.DataFrame, dict[str, dict], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Tune TiDE via strictly causal temporal CV (Mean MASE), then refit a multi-seed ensemble on test."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    n_lags = sum(1 for c in feature_cols if c.startswith("y_lag"))
    lag_cols = [f"y_lag{k}" for k in range(n_lags)]
    feat_ok = panel[feature_cols].notna().all(axis=1)
    eval_windows = list(windows)
    if test_scales is None:
        test_scales = compute_test_origin_scales(panel)

    # Precompute strictly causal joint CV folds for TiDE
    tide_folds = {}
    for rname in eval_windows:
        folds = []
        for vo, horizons in CV_FOLD_SPECS[rname]:
            scale_map = compute_causal_topic_scales(panel, cutoff_year=vo)
            X_tr, L_tr, Y_tr, M_tr = _build_joint_tide_tensors(panel, feature_cols, vo, horizon=horizon, target_scale=target_scale)
            va_df = panel[(panel["year"] == vo) & feat_ok]
            X_va = va_df[feature_cols].to_numpy(dtype=np.float32)
            L_va = va_df[lag_cols].to_numpy(dtype=np.float32) * float(target_scale)
            tk_va = va_df["topic_key"].to_numpy()
            s_va = np.array([scale_map[str(tk)] for tk in tk_va], dtype=float)
            Y_va_dict = {h: va_df[f"y_t_plus_{h}"].to_numpy(dtype=float) for h in horizons}
            folds.append((X_tr, L_tr, Y_tr, M_tr, X_va, L_va, tk_va, s_va, horizons, Y_va_dict))
        tide_folds[rname] = folds

    # 1) Temporal Backtesting CV tuning (selecting on Validation Mean MASE)
    ep_sorted = sorted(int(e) for e in epoch_grid)
    cv_rows = []
    best_params: dict[str, dict] = {}

    for rname in eval_windows:
        folds = tide_folds[rname]
        for hdim in hidden_grid:
            for drop in dropout_grid:
                for lr in lr_grid:
                    for wd in wd_grid:
                        fold_scores = {ep: [] for ep in ep_sorted}
                        for fi, (X_tr, L_tr, Y_tr, M_tr, X_va, L_va, tk_va, s_va, horizons, Y_va_dict) in enumerate(folds):
                            preds_ep = _train_tide_single(
                                X_tr, L_tr, Y_tr, M_tr, X_va, L_va,
                                hidden_dim=int(hdim),
                                dropout=float(drop),
                                lr=float(lr),
                                weight_decay=float(wd),
                                epoch_checkpoints=ep_sorted,
                                seed=42 + fi,
                                target_scale=target_scale,
                                device=dev,
                            )
                            for ep in ep_sorted:
                                yh_mat = preds_ep[ep]
                                y_trues = np.concatenate([Y_va_dict[h] for h in horizons])
                                y_preds = np.concatenate([yh_mat[:, h - 1] for h in horizons])
                                tks = np.concatenate([tk_va for _ in horizons])
                                scales = np.concatenate([s_va for _ in horizons])
                                fold_scores[ep].append(val_topic_metrics(y_trues, y_preds, tks, scales))

                        for ep in ep_sorted:
                            row = {
                                "feature_set": feature_set,
                                "window": rname,
                                "hidden_dim": int(hdim),
                                "dropout": float(drop),
                                "lr": float(lr),
                                "weight_decay": float(wd),
                                "epochs": ep,
                            }
                            row.update(_agg_fold_scores(fold_scores[ep]))
                            cv_rows.append(row)

    cv_df = pd.DataFrame(cv_rows)
    for rname in eval_windows:
        top = cv_df[cv_df["window"] == rname].sort_values(["val_mase_mean", "val_mase_median"]).iloc[0]
        best_params[rname] = {
            "hidden_dim": int(top["hidden_dim"]),
            "dropout": float(top["dropout"]),
            "lr": float(top["lr"]),
            "weight_decay": float(top["weight_decay"]),
            "epochs": int(top["epochs"]),
        }

    # 2) Refit multi-seed TiDE ensemble on each regime's full causal training pool and score untouched test
    eval_rows = []
    for rname, test_mask, global_cutoff in get_regime_configs(panel, windows=eval_windows):
        bp = best_params[rname]
        X_tr, L_tr, Y_tr, M_tr = _build_joint_tide_tensors(panel, feature_cols, global_cutoff, horizon=horizon, target_scale=target_scale)
        test_df = panel[test_mask].copy()
        assert test_df[feature_cols].notna().all().all(), f"Missing features in {rname} test set!"
        X_te = test_df[feature_cols].to_numpy(dtype=np.float32)
        L_te = test_df[lag_cols].to_numpy(dtype=np.float32) * float(target_scale)

        seed_preds = []
        for s_idx in range(n_ensemble_seeds):
            out = _train_tide_single(
                X_tr, L_tr, Y_tr, M_tr, X_te, L_te,
                hidden_dim=bp["hidden_dim"],
                dropout=bp["dropout"],
                lr=bp["lr"],
                weight_decay=bp["weight_decay"],
                epoch_checkpoints=[bp["epochs"]],
                seed=100 + s_idx,
                target_scale=target_scale,
                device=dev,
            )
            seed_preds.append(out[bp["epochs"]])

        # Median across seeds aligns cleanly with L1/MASE
        yh_ens = np.clip(np.median(np.stack(seed_preds, axis=0), axis=0), 0.0, 1.0)
        for row_i, (_, r) in enumerate(test_df.iterrows()):
            for h in range(1, horizon + 1):
                eval_rows.append({
                    "feature_set": feature_set,
                    "window": rname,
                    "model": model_name,
                    "unique_id": r["topic_key"],
                    "topic_name": r["topic_name"],
                    "subfield": r["subfield"],
                    "h": h,
                    "ds": int(r[f"target_year_{h}"]),
                    "y_true": float(r[f"y_t_plus_{h}"]),
                    "y_pred": float(yh_ens[row_i, h - 1]),
                })

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    eval_df, per_topic, summary_all = evaluate_predictions(
        pd.DataFrame(eval_rows), panel=panel, feature_set=feature_set, test_scales=test_scales
    )
    return cv_df, best_params, eval_df, per_topic, summary_all


def plot_tide_tuning(
    cv_df: pd.DataFrame,
    best_params: dict[str, dict],
    save_path: Path,
    title: str = "TiDE (PyTorch L1) — Temporal Backtesting CV Tuning (Mean MASE)",
) -> Path:
    """Plot Validation Mean MASE vs. hidden_dim and dropout at each regime's best (lr, weight_decay, epochs)."""
    fig, axes = plt.subplots(1, len(WINDOWS), figsize=(15.5, 4.5), constrained_layout=True)
    hdim_order = sorted(cv_df["hidden_dim"].unique().tolist())
    drop_vals = sorted(cv_df["dropout"].unique().tolist())
    styles = [("o-", "#1f77b4"), ("s--", "#ff7f0e"), ("^:", "#2ca02c")]

    for ax, rname in zip(axes, WINDOWS):
        bp = best_params[rname]
        sub_cv = cv_df[
            (cv_df["window"] == rname)
            & (cv_df["lr"] == bp["lr"])
            & (cv_df["weight_decay"] == bp["weight_decay"])
            & (cv_df["epochs"] == bp["epochs"])
        ]
        for i, d_val in enumerate(drop_vals):
            style, col = styles[i % len(styles)]
            s = sub_cv[sub_cv["dropout"] == d_val].set_index("hidden_dim").reindex(hdim_order)
            ax.plot(range(len(hdim_order)), s["val_mase_mean"], style, color=col, linewidth=1.8, markersize=6, label=f"dropout={d_val}")
        best_val = cv_df[cv_df["window"] == rname].sort_values(["val_mase_mean", "val_mase_median"]).iloc[0]["val_mase_mean"]
        ax.scatter([hdim_order.index(bp["hidden_dim"])], [best_val], s=140, facecolors="none", edgecolors="#d62728", linewidths=2.2, zorder=5, label="Selected")
        ax.set_xticks(range(len(hdim_order)))
        ax.set_xticklabels([str(v) for v in hdim_order])
        ax.set_xlabel("hidden_dim")
        ax.set_ylabel("Validation Mean MASE")
        ax.set_title(
            f"{rname.capitalize()} (lr={bp['lr']:g}, wd={bp['weight_decay']:g}, ep={bp['epochs']})\n"
            f"Best CV Mean MASE = {best_val:.3f}",
            fontsize=9.6,
            fontweight="bold",
        )
        ax.grid(alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].legend(fontsize=8.2, frameon=False)
    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


# =============================================================================
# 8. Post-Hoc Cross-Model Permutation Importance (Simplex-Normalized Δ MASE)
# =============================================================================
def compute_cross_model_permutation_importance(
    panel: pd.DataFrame,
    feature_cols: list[str],
    cache_csv: Path,
    windows: Sequence[str] = ("established", "full"),
    horizon: int = 3,
    n_repeats_fast: int = 10,
    n_repeats_tabpfn: int = 5,
    rf_max_feat_grid: Sequence[float] = (0.25, 0.5, 0.75, 1.0),
    feature_set: str = "pub_all",
    load_if_exists: bool = True,
    device: str | None = None,
) -> pd.DataFrame:
    """Compute post-hoc permutation importance (`Δ Mean/Median MASE`) for all 4 Tier 2 models.

    Evaluates every non-lag covariate in `feature_cols` across `HuberRidge`, `RandomForest`,
    `TiDE`, and `TabPFN_v2` with per-model CSV checkpointing. `TabPFN_v2` runs strictly at
    single-regime batch size (292 rows per `predict()` call) to avoid GPU VRAM spikes.
    """
    cache_csv = Path(cache_csv)
    target_models = {"HuberRidge", "RandomForest", "TiDE", "TabPFN_v2"}
    if load_if_exists and cache_csv.exists():
        cached = pd.read_csv(cache_csv)
        if target_models.issubset(set(cached["model"].unique())):
            return cached[~cached["feature"].str.startswith("y_lag")].reset_index(drop=True)

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    eval_windows = tuple(windows)
    n_lags = sum(1 for c in feature_cols if c.startswith("y_lag"))
    lag_cols = [f"y_lag{k}" for k in range(n_lags)]
    cov_indices = [(j, c) for j, c in enumerate(feature_cols) if not c.startswith("y_lag")]
    feat_ok = panel[feature_cols].notna().all(axis=1)
    test_scales = compute_test_origin_scales(panel)
    cv_folds = build_temporal_cv_folds(panel, feature_cols, windows=eval_windows)

    rows: list[dict] = []
    done_models: set[str] = set()
    if cache_csv.exists():
        prev = pd.read_csv(cache_csv)
        rows = prev.to_dict("records")
        done_models = set(prev["model"].unique())

    def _save_ckpt() -> None:
        cache_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(cache_csv, index=False)

    def _append_rows(model_name: str, rname: str, base_m: dict, d_mean: np.ndarray, d_med: np.ndarray) -> None:
        for idx_k, (_, col) in enumerate(cov_indices):
            rows.append({
                "model": model_name,
                "window": rname,
                "feature": col,
                "base_mase_mean": base_m["mase_mean"],
                "base_mase_median": base_m["mase_median"],
                "perm_mase_mean": float(d_mean[idx_k].mean()),
                "perm_mase_std": float(d_mean[idx_k].std()),
                "perm_mase_median": float(d_med[idx_k].mean()),
            })

    # 1. HuberRidge
    if "HuberRidge" not in done_models:
        _, h_bp = tune_huber_ridge(cv_folds, max_iter=1000, feature_set=feature_set)
        for rname, test_mask, global_cutoff in get_regime_configs(panel, windows=eval_windows):
            te = panel[test_mask].copy()
            X_te = te[feature_cols].to_numpy(dtype=float)
            tk_te = te["topic_key"].to_numpy()
            s_te = np.array([test_scales[(rname, str(tk))] for tk in tk_te], dtype=float)
            yt_all = np.concatenate([te[f"y_t_plus_{h}"].to_numpy(dtype=float) for h in range(1, horizon + 1)])
            tk_all, s_all = np.concatenate([tk_te] * horizon), np.concatenate([s_te] * horizon)

            p = dict(h_bp[rname])
            tscale = float(p.pop("_target_scale", 1000.0))
            pipes = {}
            for h in range(1, horizon + 1):
                tr = panel[(panel[f"target_year_{h}"] <= global_cutoff) & feat_ok & panel[f"y_t_plus_{h}"].notna()]
                pipe = _build_huber_pipe(**p)
                pipe.fit(tr[feature_cols].to_numpy(dtype=float), tr[f"y_t_plus_{h}"].to_numpy(dtype=float) * tscale)
                pipes[h] = pipe

            y_base = np.concatenate([np.clip(pipes[h].predict(X_te) / tscale, 0.0, 1.0) for h in range(1, horizon + 1)])
            base_m = val_topic_metrics(yt_all, y_base, tk_all, s_all, normalize_simplex=True)
            rng = np.random.default_rng(12345)
            d_mean = np.zeros((len(cov_indices), n_repeats_fast))
            d_med = np.zeros((len(cov_indices), n_repeats_fast))
            for idx_k, (j, _) in enumerate(cov_indices):
                for rep in range(n_repeats_fast):
                    Xp = X_te.copy()
                    Xp[:, j] = rng.permutation(Xp[:, j])
                    yp = np.concatenate([np.clip(pipes[h].predict(Xp) / tscale, 0.0, 1.0) for h in range(1, horizon + 1)])
                    pm = val_topic_metrics(yt_all, yp, tk_all, s_all, normalize_simplex=True)
                    d_mean[idx_k, rep] = pm["mase_mean"] - base_m["mase_mean"]
                    d_med[idx_k, rep] = pm["mase_median"] - base_m["mase_median"]
            _append_rows("HuberRidge", rname, base_m, d_mean, d_med)
        _save_ckpt()

    # 2. RandomForest
    if "RandomForest" not in done_models:
        _, r_bp = tune_random_forest(cv_folds, max_feat_grid=rf_max_feat_grid, feature_set=feature_set)
        for rname, test_mask, global_cutoff in get_regime_configs(panel, windows=eval_windows):
            te = panel[test_mask].copy()
            X_te = te[feature_cols].to_numpy(dtype=float)
            tk_te = te["topic_key"].to_numpy()
            s_te = np.array([test_scales[(rname, str(tk))] for tk in tk_te], dtype=float)
            yt_all = np.concatenate([te[f"y_t_plus_{h}"].to_numpy(dtype=float) for h in range(1, horizon + 1)])
            tk_all, s_all = np.concatenate([tk_te] * horizon), np.concatenate([s_te] * horizon)

            rfs = {}
            for h in range(1, horizon + 1):
                tr = panel[(panel[f"target_year_{h}"] <= global_cutoff) & feat_ok & panel[f"y_t_plus_{h}"].notna()]
                rf = RandomForestRegressor(**r_bp[rname], random_state=42 + h, n_jobs=-1)
                rf.fit(tr[feature_cols].to_numpy(dtype=float), tr[f"y_t_plus_{h}"].to_numpy(dtype=float))
                rfs[h] = rf

            y_base = np.concatenate([np.clip(rfs[h].predict(X_te), 0.0, 1.0) for h in range(1, horizon + 1)])
            base_m = val_topic_metrics(yt_all, y_base, tk_all, s_all, normalize_simplex=True)
            rng = np.random.default_rng(12345)
            d_mean = np.zeros((len(cov_indices), n_repeats_fast))
            d_med = np.zeros((len(cov_indices), n_repeats_fast))
            for idx_k, (j, _) in enumerate(cov_indices):
                for rep in range(n_repeats_fast):
                    Xp = X_te.copy()
                    Xp[:, j] = rng.permutation(Xp[:, j])
                    yp = np.concatenate([np.clip(rfs[h].predict(Xp), 0.0, 1.0) for h in range(1, horizon + 1)])
                    pm = val_topic_metrics(yt_all, yp, tk_all, s_all, normalize_simplex=True)
                    d_mean[idx_k, rep] = pm["mase_mean"] - base_m["mase_mean"]
                    d_med[idx_k, rep] = pm["mase_median"] - base_m["mase_median"]
            _append_rows("RandomForest", rname, base_m, d_mean, d_med)
        _save_ckpt()

    # 3. TiDE
    if "TiDE" not in done_models:
        _, t_bp, _, _, _ = tune_and_evaluate_tide(
            panel, feature_cols, feature_set=feature_set, horizon=horizon,
            test_scales=test_scales, windows=eval_windows,
        )
        for rname, test_mask, global_cutoff in get_regime_configs(panel, windows=eval_windows):
            bp = t_bp[rname]
            X_tr, L_tr, Y_tr, M_tr = _build_joint_tide_tensors(panel, feature_cols, global_cutoff, horizon=horizon, target_scale=1000.0)
            te = panel[test_mask].copy()
            X_te = te[feature_cols].to_numpy(dtype=np.float32)
            L_te = te[lag_cols].to_numpy(dtype=np.float32) * 1000.0
            n_te = len(X_te)
            tk_te = te["topic_key"].to_numpy()
            s_te = np.array([test_scales[(rname, str(tk))] for tk in tk_te], dtype=float)
            yt_all = np.concatenate([te[f"y_t_plus_{h}"].to_numpy(dtype=float) for h in range(1, horizon + 1)])
            tk_all, s_all = np.concatenate([tk_te] * horizon), np.concatenate([s_te] * horizon)

            rng = np.random.default_rng(12345)
            X_list = [X_te]
            for j, _ in cov_indices:
                for _ in range(n_repeats_fast):
                    Xp = X_te.copy()
                    Xp[:, j] = rng.permutation(Xp[:, j])
                    X_list.append(Xp)
            X_big = np.vstack(X_list)
            L_big = np.tile(L_te, (len(X_list), 1))

            seed_outs = [
                _train_tide_single(
                    X_tr, L_tr, Y_tr, M_tr, X_big, L_big,
                    hidden_dim=bp["hidden_dim"], dropout=bp["dropout"], lr=bp["lr"],
                    weight_decay=bp["weight_decay"], epoch_checkpoints=[bp["epochs"]],
                    seed=100 + s_idx, target_scale=1000.0, device=dev,
                )[bp["epochs"]]
                for s_idx in range(3)
            ]
            ens_big = np.clip(np.median(np.stack(seed_outs, axis=0), axis=0), 0.0, 1.0)
            y_base = np.concatenate([ens_big[:n_te, h] for h in range(horizon)])
            base_m = val_topic_metrics(yt_all, y_base, tk_all, s_all, normalize_simplex=True)

            d_mean = np.zeros((len(cov_indices), n_repeats_fast))
            d_med = np.zeros((len(cov_indices), n_repeats_fast))
            slot = 1
            for idx_k in range(len(cov_indices)):
                for rep in range(n_repeats_fast):
                    a, b = slot * n_te, (slot + 1) * n_te
                    yp = np.concatenate([ens_big[a:b, h] for h in range(horizon)])
                    pm = val_topic_metrics(yt_all, yp, tk_all, s_all, normalize_simplex=True)
                    d_mean[idx_k, rep] = pm["mase_mean"] - base_m["mase_mean"]
                    d_med[idx_k, rep] = pm["mase_median"] - base_m["mase_median"]
                    slot += 1
            _append_rows("TiDE", rname, base_m, d_mean, d_med)
        _save_ckpt()

    # 4. TabPFN_v2 (strictly 292 rows per predict() call to prevent GPU VRAM/power spikes)
    if "TabPFN_v2" not in done_models:
        tab_params = {"n_estimators": 8, "output_type": "median", "device": dev}
        for rname, test_mask, global_cutoff in get_regime_configs(panel, windows=eval_windows):
            te = panel[test_mask].copy()
            X_te = te[feature_cols].to_numpy(dtype=float)
            tk_te = te["topic_key"].to_numpy()
            s_te = np.array([test_scales[(rname, str(tk))] for tk in tk_te], dtype=float)
            yt_all = np.concatenate([te[f"y_t_plus_{h}"].to_numpy(dtype=float) for h in range(1, horizon + 1)])
            tk_all, s_all = np.concatenate([tk_te] * horizon), np.concatenate([s_te] * horizon)

            rng = np.random.default_rng(12345)
            perm_mats = [
                [
                    np.column_stack([rng.permutation(X_te[:, k]) if k == j else X_te[:, k] for k in range(X_te.shape[1])])
                    for _ in range(n_repeats_tabpfn)
                ]
                for j, _ in cov_indices
            ]
            base_h = {}
            perm_h = {h: [[None] * n_repeats_tabpfn for _ in range(len(cov_indices))] for h in range(1, horizon + 1)}
            for h in range(1, horizon + 1):
                tr = panel[(panel[f"target_year_{h}"] <= global_cutoff) & feat_ok & panel[f"y_t_plus_{h}"].notna()]
                reg = _make_tabpfn_regressor(tab_params, h)
                reg.fit(tr[feature_cols].to_numpy(dtype=float), tr[f"y_t_plus_{h}"].to_numpy(dtype=float))
                base_h[h] = np.clip(np.asarray(reg.predict(X_te, output_type="median"), dtype=float), 0.0, 1.0)
                for idx_k in range(len(cov_indices)):
                    for rep in range(n_repeats_tabpfn):
                        yh = np.asarray(reg.predict(perm_mats[idx_k][rep], output_type="median"), dtype=float)
                        perm_h[h][idx_k][rep] = np.clip(yh, 0.0, 1.0)
                        time.sleep(0.05)
                    if dev == "cuda":
                        torch.cuda.empty_cache()
                del reg
                if dev == "cuda":
                    torch.cuda.empty_cache()

            y_base = np.concatenate([base_h[h] for h in range(1, horizon + 1)])
            base_m = val_topic_metrics(yt_all, y_base, tk_all, s_all, normalize_simplex=True)
            d_mean = np.zeros((len(cov_indices), n_repeats_tabpfn))
            d_med = np.zeros((len(cov_indices), n_repeats_tabpfn))
            for idx_k in range(len(cov_indices)):
                for rep in range(n_repeats_tabpfn):
                    yp = np.concatenate([perm_h[h][idx_k][rep] for h in range(1, horizon + 1)])
                    pm = val_topic_metrics(yt_all, yp, tk_all, s_all, normalize_simplex=True)
                    d_mean[idx_k, rep] = pm["mase_mean"] - base_m["mase_mean"]
                    d_med[idx_k, rep] = pm["mase_median"] - base_m["mase_median"]
            _append_rows("TabPFN_v2", rname, base_m, d_mean, d_med)
        _save_ckpt()

    out = pd.read_csv(cache_csv)
    return out[~out["feature"].str.startswith("y_lag")].reset_index(drop=True)


# =============================================================================
# 9. Tier 3 — Strictly Causal Stage-1 OOF Residuals & Stage-2 Huber-Ridge
# =============================================================================
def generate_causal_oof_predictions(
    panel: pd.DataFrame,
    feature_cols: list[str],
    base_tier: str,
    cache_parquet: Path,
    origin_specs: Sequence[tuple[int, tuple[int, ...], list[tuple[int, list[int]]]]] = (
        (2020, (1, 2), [(2014, [1, 2, 3]), (2017, [1, 2, 3])]),
        (2021, (1,),   [(2015, [1, 2, 3]), (2018, [1, 2, 3])]),
    ),
    load_if_exists: bool = True,
    device: str | None = None,
) -> pd.DataFrame:
    """Generate strictly causal Stage-1 OOF predictions & MASE-scaled residuals for all 4 models.

    At each pre-test origin `t` (default: `2020` for `h=1,2` and `2021` for `h=1`, all targets <= 2022),
    hyperparameters are tuned strictly on inner CV folds ending <= `t`, models are refit on targets <= `t`,
    and predictions are simplex-normalized across all 292 topics before computing `residual` and `u_target`.
    """
    cache_parquet = Path(cache_parquet)
    target_models = {"HuberRidge", "RandomForest", "TiDE", "TabPFN_v2"}
    if load_if_exists and cache_parquet.exists():
        cached = pd.read_parquet(cache_parquet)
        if target_models.issubset(set(cached["model"].unique())):
            return cached

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    feat_ok = panel[feature_cols].notna().all(axis=1)
    n_lags = sum(1 for c in feature_cols if c.startswith("y_lag"))
    lag_cols = [f"y_lag{k}" for k in range(n_lags)]
    rf_mf_grid = (0.25, 0.5, 0.75, 1.0) if len(feature_cols) > 4 else (1, 2, 3, len(feature_cols))

    rows: list[dict] = []
    done_models: set[str] = set()
    if cache_parquet.exists():
        prev = pd.read_parquet(cache_parquet)
        rows = prev.to_dict("records")
        done_models = set(prev["model"].unique())

    def _save_ckpt() -> None:
        cache_parquet.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(cache_parquet, index=False)

    def _append_block(model_name: str, origin_yr: int, h: int, orig_df: pd.DataFrame, y_raw: np.ndarray, scales: dict) -> None:
        y_sim = normalize_simplex_array(y_raw)
        y_true = orig_df[f"y_t_plus_{h}"].to_numpy(dtype=float)
        ds_arr = orig_df[f"target_year_{h}"].to_numpy(dtype=int)
        for tk, tname, sf, ds_val, yt, yp in zip(
            orig_df["topic_key"].to_numpy(),
            orig_df["topic_name"].to_numpy(),
            orig_df["subfield"].to_numpy(),
            ds_arr,
            y_true,
            y_sim,
        ):
            sc = float(scales[str(tk)])
            res = float(yt - yp)
            rows.append({
                "base_tier": base_tier,
                "model": model_name,
                "origin_year": int(origin_yr),
                "h": int(h),
                "ds": int(ds_val),
                "unique_id": str(tk),
                "topic_name": str(tname),
                "subfield": str(sf),
                "y_true": float(yt),
                "y_pred_base": float(yp),
                "causal_scale": sc,
                "residual": res,
                "u_target": float(res / (h * sc)),
            })

    # Precompute custom CV folds, origin slices, and causal scales per OOF origin
    origin_ctx = {}
    for origin_yr, h_tuple, fold_specs in origin_specs:
        key = f"oof_{origin_yr}"
        origin_ctx[origin_yr] = {
            "key": key,
            "horizons": tuple(h_tuple),
            "fold_specs": fold_specs,
            "cv_folds": build_temporal_cv_folds(panel, feature_cols, fold_specs={key: list(fold_specs)}, windows=[key]),
            "orig_df": panel[(panel["year"] == int(origin_yr)) & feat_ok].sort_values("topic_key").reset_index(drop=True),
            "scales": compute_causal_topic_scales(panel, cutoff_year=int(origin_yr)),
        }

    # 1. HuberRidge
    if "HuberRidge" not in done_models:
        for origin_yr, ctx in origin_ctx.items():
            _, bp = tune_huber_ridge(ctx["cv_folds"], max_iter=1000, feature_set=base_tier)
            params = bp[ctx["key"]]
            X_te = ctx["orig_df"][feature_cols].to_numpy(dtype=float)
            for h in ctx["horizons"]:
                tr = panel[(panel[f"target_year_{h}"] <= origin_yr) & feat_ok & panel[f"y_t_plus_{h}"].notna()]
                y_raw, _ = fit_predict_huber(
                    tr[feature_cols].to_numpy(dtype=float), tr[f"y_t_plus_{h}"].to_numpy(dtype=float), X_te, params, h
                )
                _append_block("HuberRidge", origin_yr, h, ctx["orig_df"], y_raw, ctx["scales"])
        _save_ckpt()

    # 2. RandomForest
    if "RandomForest" not in done_models:
        for origin_yr, ctx in origin_ctx.items():
            _, bp = tune_random_forest(ctx["cv_folds"], max_feat_grid=rf_mf_grid, feature_set=base_tier)
            params = bp[ctx["key"]]
            X_te = ctx["orig_df"][feature_cols].to_numpy(dtype=float)
            for h in ctx["horizons"]:
                tr = panel[(panel[f"target_year_{h}"] <= origin_yr) & feat_ok & panel[f"y_t_plus_{h}"].notna()]
                y_raw, _ = fit_predict_rf(
                    tr[feature_cols].to_numpy(dtype=float), tr[f"y_t_plus_{h}"].to_numpy(dtype=float), X_te, params, h
                )
                _append_block("RandomForest", origin_yr, h, ctx["orig_df"], y_raw, ctx["scales"])
        _save_ckpt()

    # 3. TiDE (strictly causal CV tuning per origin + 3-seed median ensemble refit)
    if "TiDE" not in done_models:
        for origin_yr, ctx in origin_ctx.items():
            max_h = 3
            best_score = (float("inf"), float("inf"))
            best_cfg: dict = {}
            for hd in (32, 64):
                for dr in (0.0, 0.1):
                    for lr in (1e-3, 3e-3):
                        ckpt_scores: dict[int, list[dict]] = {ep: [] for ep in (60, 120, 200)}
                        for vo, h_list in ctx["fold_specs"]:
                            X_tr, L_tr, Y_tr, M_tr = _build_joint_tide_tensors(
                                panel, feature_cols, vo, horizon=max_h, target_scale=1000.0
                            )
                            va_df = panel[(panel["year"] == vo) & feat_ok].copy()
                            X_va = va_df[feature_cols].to_numpy(dtype=np.float32)
                            L_va = va_df[lag_cols].to_numpy(dtype=np.float32) * 1000.0
                            va_tk = va_df["topic_key"].to_numpy()
                            va_sc = compute_causal_topic_scales(panel, cutoff_year=vo)
                            s_va = np.array([va_sc[str(tk)] for tk in va_tk], dtype=float)
                            preds_ep = _train_tide_single(
                                X_tr, L_tr, Y_tr, M_tr, X_va, L_va,
                                hidden_dim=hd, dropout=dr, lr=lr, weight_decay=1e-4,
                                epoch_checkpoints=(60, 120, 200), seed=42, target_scale=1000.0, device=dev,
                            )
                            for ep, ymat in preds_ep.items():
                                yt_all, yp_all, tk_all, sc_all = [], [], [], []
                                for h in h_list:
                                    mask_h = va_df[f"y_t_plus_{h}"].notna().to_numpy()
                                    yt_all.append(va_df.loc[mask_h, f"y_t_plus_{h}"].to_numpy(dtype=float))
                                    yp_all.append(np.clip(ymat[mask_h, h - 1], 0.0, 1.0))
                                    tk_all.append(va_tk[mask_h])
                                    sc_all.append(s_va[mask_h])
                                ckpt_scores[ep].append(
                                    val_topic_metrics(
                                        np.concatenate(yt_all), np.concatenate(yp_all),
                                        np.concatenate(tk_all), np.concatenate(sc_all),
                                        normalize_simplex=True,
                                    )
                                )
                        for ep, fdicts in ckpt_scores.items():
                            agg = _agg_fold_scores(fdicts)
                            sc_pair = (agg["val_mase_mean"], agg["val_mase_median"])
                            if sc_pair < best_score:
                                best_score = sc_pair
                                best_cfg = {"hidden_dim": hd, "dropout": dr, "lr": lr, "weight_decay": 1e-4, "epochs": ep}

            X_tr, L_tr, Y_tr, M_tr = _build_joint_tide_tensors(
                panel, feature_cols, origin_yr, horizon=max_h, target_scale=1000.0
            )
            X_te = ctx["orig_df"][feature_cols].to_numpy(dtype=np.float32)
            L_te = ctx["orig_df"][lag_cols].to_numpy(dtype=np.float32) * 1000.0
            seed_outs = [
                _train_tide_single(
                    X_tr, L_tr, Y_tr, M_tr, X_te, L_te,
                    hidden_dim=best_cfg["hidden_dim"], dropout=best_cfg["dropout"],
                    lr=best_cfg["lr"], weight_decay=best_cfg["weight_decay"],
                    epoch_checkpoints=(best_cfg["epochs"],), seed=100 + s_idx,
                    target_scale=1000.0, device=dev,
                )[best_cfg["epochs"]]
                for s_idx in range(3)
            ]
            y_ens = np.clip(np.median(np.stack(seed_outs, axis=0), axis=0), 0.0, 1.0)
            for h in ctx["horizons"]:
                _append_block("TiDE", origin_yr, h, ctx["orig_df"], y_ens[:, h - 1], ctx["scales"])
        if dev == "cuda":
            torch.cuda.empty_cache()
        _save_ckpt()

    # 4. TabPFN_v2 (strictly single-origin 292-row predict calls for GPU safety)
    if "TabPFN_v2" not in done_models:
        tab_params = {"n_estimators": 8, "output_type": "median", "device": dev}
        for origin_yr, ctx in origin_ctx.items():
            X_te = ctx["orig_df"][feature_cols].to_numpy(dtype=float)
            for h in ctx["horizons"]:
                tr = panel[(panel[f"target_year_{h}"] <= origin_yr) & feat_ok & panel[f"y_t_plus_{h}"].notna()]
                y_raw, _ = fit_predict_tabpfn(
                    tr[feature_cols].to_numpy(dtype=float), tr[f"y_t_plus_{h}"].to_numpy(dtype=float), X_te, tab_params, h
                )
                _append_block("TabPFN_v2", origin_yr, h, ctx["orig_df"], y_raw, ctx["scales"])
                if dev == "cuda":
                    torch.cuda.empty_cache()
                time.sleep(0.05)
        _save_ckpt()

    return pd.read_parquet(cache_parquet)


def _standardize_cross_sectional(
    df: pd.DataFrame,
    feature_cols: list[str],
    year_col: str = "year",
) -> pd.DataFrame:
    """Z-score each feature strictly cross-sectionally across topics within each calendar year."""
    out = df[[year_col, "topic_key"] + feature_cols].copy()
    for c in feature_cols:
        grp = out.groupby(year_col)[c]
        mu = grp.transform("mean")
        sd = grp.transform("std").replace(0.0, 1.0).fillna(1.0)
        out[c] = (out[c] - mu) / sd
    return out


def fit_predict_stage2_huber_ridge(
    oof_df: pd.DataFrame,
    base_test_pred: pd.DataFrame,
    panel: pd.DataFrame,
    stage2_cols: list[str],
    model_name: str,
    variant_tag: str,
    test_scales: dict[tuple[str, str], float],
    alpha_grid: Sequence[float] = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, float("inf")),
    epsilon_grid: Sequence[float] = (1.35, 1.75),
    allow_zero_fallback: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Fit a causal Stage-2 Huber-Ridge residual correction (`fit_intercept=False`) on OOF errors.

    Targets the annualized causal-scale-normalized residual `u = (y_true - y_pred_base) / (h * s_{k,t})`.
    Uses strictly temporal inner validation (`2020->2021` train, `2021->2022` & `2020->2022` val) when
    both 2020 and 2021 origins are available, or 5-fold cross-topic CV when only 2021 is available
    (e.g., when `cshare_growth` is included). Applies exact simplex post-processing at test time (2023–2025).
    """
    # Cross-sectionally standardize Stage-2 features within each calendar year (strictly causal)
    z_panel = _standardize_cross_sectional(panel, stage2_cols, year_col="year")
    z_panel = z_panel.rename(columns={"topic_key": "unique_id", "year": "origin_year"})

    oof_m = oof_df[oof_df["model"] == model_name].merge(
        z_panel, on=["unique_id", "origin_year"], how="left", validate="many_to_one"
    )
    oof_m = oof_m[oof_m[stage2_cols].notna().all(axis=1)].copy().reset_index(drop=True)
    avail_origins = sorted(oof_m["origin_year"].unique().tolist())

    cand_alphas = [float(a) for a in alpha_grid if (allow_zero_fallback or np.isfinite(a))]

    def _fit_u_hat(X_tr: np.ndarray, u_tr: np.ndarray, X_va: np.ndarray, alpha: float, eps: float) -> np.ndarray:
        if not np.isfinite(alpha):
            return np.zeros(len(X_va), dtype=float)
        reg = HuberRegressor(alpha=alpha, epsilon=eps, fit_intercept=False, max_iter=1000)
        reg.fit(X_tr, u_tr)
        return np.asarray(reg.predict(X_va), dtype=float)

    # Inner hyperparameter tuning (strictly causal, zero test-set information)
    best_alpha = float("inf")
    best_eps = float(epsilon_grid[0])
    val_mase_base = float("nan")
    val_mase_best = float("inf")

    if 2020 in avail_origins and 2021 in avail_origins:
        cv_mode = "temporal_2020_to_2021"
        tr_cv = oof_m[(oof_m["origin_year"] == 2020) & (oof_m["h"] == 1)].reset_index(drop=True)
        va_blocks = [
            oof_m[(oof_m["origin_year"] == 2021) & (oof_m["h"] == 1)].reset_index(drop=True),
            oof_m[(oof_m["origin_year"] == 2020) & (oof_m["h"] == 2)].reset_index(drop=True),
        ]
        va_blocks = [b for b in va_blocks if len(b) > 0]
        X_tr_cv = tr_cv[stage2_cols].to_numpy(dtype=float)
        u_tr_cv = tr_cv["u_target"].to_numpy(dtype=float)

        def _score_temporal(alpha: float, eps: float) -> float:
            block_mases = []
            for blk in va_blocks:
                u_va = _fit_u_hat(X_tr_cv, u_tr_cv, blk[stage2_cols].to_numpy(dtype=float), alpha, eps)
                y_corr = blk["y_pred_base"].to_numpy(dtype=float) + blk["h"].to_numpy(dtype=float) * blk["causal_scale"].to_numpy(dtype=float) * u_va
                y_sim = normalize_simplex_array(y_corr)
                mase_b = np.abs(blk["y_true"].to_numpy(dtype=float) - y_sim) / blk["causal_scale"].to_numpy(dtype=float)
                block_mases.append(float(np.mean(mase_b)))
            return float(np.mean(block_mases))

        val_mase_base = _score_temporal(float("inf"), float(epsilon_grid[0]))
        # Iterate from largest alpha (strongest shrinkage) to smallest so ties prefer stronger shrinkage
        for a in sorted(cand_alphas, reverse=True):
            eps_list = (float(epsilon_grid[0]),) if not np.isfinite(a) else tuple(float(e) for e in epsilon_grid)
            for eps in eps_list:
                sc = _score_temporal(a, eps)
                if sc < val_mase_best - 1e-12:
                    val_mase_best = sc
                    best_alpha = a
                    best_eps = eps
    else:
        cv_mode = "5fold_cross_topic_2021"
        rng = np.random.default_rng(42)
        topics = np.array(sorted(oof_m["unique_id"].unique()))
        perm = rng.permutation(len(topics))
        fold_map = {str(topics[idx]): int(pos % 5) for pos, idx in enumerate(perm)}
        fold_ids = oof_m["unique_id"].map(fold_map).to_numpy(dtype=int)
        X_all_cv = oof_m[stage2_cols].to_numpy(dtype=float)
        u_all_cv = oof_m["u_target"].to_numpy(dtype=float)
        yb_all = oof_m["y_pred_base"].to_numpy(dtype=float)
        yt_all = oof_m["y_true"].to_numpy(dtype=float)
        sc_all = oof_m["causal_scale"].to_numpy(dtype=float)
        h_all = oof_m["h"].to_numpy(dtype=float)

        def _score_kfold(alpha: float, eps: float) -> float:
            u_oof_hat = np.zeros(len(oof_m), dtype=float)
            for k in range(5):
                tr_m, va_m = fold_ids != k, fold_ids == k
                u_oof_hat[va_m] = _fit_u_hat(X_all_cv[tr_m], u_all_cv[tr_m], X_all_cv[va_m], alpha, eps)
            y_corr = yb_all + h_all * sc_all * u_oof_hat
            y_sim = normalize_simplex_array(y_corr)
            return float(np.mean(np.abs(yt_all - y_sim) / sc_all))

        val_mase_base = _score_kfold(float("inf"), float(epsilon_grid[0]))
        for a in sorted(cand_alphas, reverse=True):
            eps_list = (float(epsilon_grid[0]),) if not np.isfinite(a) else tuple(float(e) for e in epsilon_grid)
            for eps in eps_list:
                sc = _score_kfold(a, eps)
                if sc < val_mase_best - 1e-12:
                    val_mase_best = sc
                    best_alpha = a
                    best_eps = eps

    # Final Stage-2 refit on all available causal OOF rows
    z_test = z_panel[z_panel["origin_year"] == 2022][["unique_id"] + stage2_cols].copy()
    te = base_test_pred[base_test_pred["window"] == "full"].copy()
    te = te.merge(z_test, on="unique_id", how="left", validate="many_to_one")

    if not np.isfinite(best_alpha):
        u_hat_test = np.zeros(len(te), dtype=float)
        coefs = {c: 0.0 for c in stage2_cols}
    else:
        reg_final = HuberRegressor(alpha=best_alpha, epsilon=best_eps, fit_intercept=False, max_iter=1000)
        reg_final.fit(oof_m[stage2_cols].to_numpy(dtype=float), oof_m["u_target"].to_numpy(dtype=float))
        u_hat_test = np.asarray(reg_final.predict(te[stage2_cols].to_numpy(dtype=float)), dtype=float)
        coefs = {c: float(w) for c, w in zip(stage2_cols, reg_final.coef_)}

    s_test = np.array([test_scales[("full", str(tk))] for tk in te["unique_id"].to_numpy()], dtype=float)
    y_pred_corr_raw = te["y_pred"].to_numpy(dtype=float) + te["h"].to_numpy(dtype=float) * s_test * u_hat_test

    pred_in = pd.DataFrame({
        "window": "full",
        "model": model_name,
        "unique_id": te["unique_id"].astype(str).to_numpy(),
        "topic_name": te["topic_name"].to_numpy(),
        "subfield": te["subfield"].to_numpy(),
        "h": te["h"].to_numpy(dtype=int),
        "ds": te["ds"].to_numpy(dtype=int),
        "y_true": te["y_true"].to_numpy(dtype=float),
        "y_pred_raw": y_pred_corr_raw,
        "y_pred": np.clip(y_pred_corr_raw, 0.0, 1.0),
    })
    eval_df, per_topic_df, summary_df = evaluate_predictions(
        pred_in, panel=panel, feature_set=variant_tag, test_scales=test_scales
    )
    meta = {
        "model": model_name,
        "variant": variant_tag,
        "cv_mode": cv_mode,
        "n_oof_rows": int(len(oof_m)),
        "avail_origins": avail_origins,
        "best_alpha": float(best_alpha),
        "best_epsilon": float(best_eps),
        "val_mase_base": float(val_mase_base),
        "val_mase_best": float(val_mase_best),
        "selected_nonzero": bool(np.isfinite(best_alpha)),
        "coefs": coefs,
    }
    return eval_df, per_topic_df, summary_df, meta


def fit_predict_stage2_nonlinear(
    oof_df: pd.DataFrame,
    base_test_pred: pd.DataFrame,
    panel: pd.DataFrame,
    stage2_cols: list[str],
    model_name: str,
    variant_tag: str,
    test_scales: dict[tuple[str, str], float],
    learner: str = "rf",
    gamma_grid: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
    rf_depth_grid: Sequence[int] = (2, 3, 4),
    rf_leaf_grid: Sequence[int] = (15, 30, 50),
    allow_zero_fallback: bool = True,
    device: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Fit a causal nonlinear Stage-2 residual learner (`rf` or `tabpfn`) with shrinkage `gamma`.

    Predictions `u_hat` are cross-sectionally mean-centered per origin year (matching the
    `fit_intercept=False` fairness constraint of Stage-2 Huber-Ridge), then scaled by a causally
    tuned shrinkage weight `gamma in [0, 1]` before simplex post-processing.
    `tabpfn` strictly passes 292 rows per `predict()` call for GPU memory safety.
    """
    if learner not in ("rf", "tabpfn"):
        raise ValueError(f"Unsupported Stage-2 nonlinear learner: {learner!r}")

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    z_panel = _standardize_cross_sectional(panel, stage2_cols, year_col="year")
    z_panel = z_panel.rename(columns={"topic_key": "unique_id", "year": "origin_year"})

    oof_m = oof_df[oof_df["model"] == model_name].merge(
        z_panel, on=["unique_id", "origin_year"], how="left", validate="many_to_one"
    )
    oof_m = oof_m[oof_m[stage2_cols].notna().all(axis=1)].copy().reset_index(drop=True)
    avail_origins = sorted(oof_m["origin_year"].unique().tolist())

    cand_gammas = [float(g) for g in gamma_grid if (allow_zero_fallback or g > 0.0)]

    def _fit_pred_raw(X_tr: np.ndarray, u_tr: np.ndarray, X_va: np.ndarray, cfg: dict) -> np.ndarray:
        if learner == "rf":
            reg = RandomForestRegressor(
                n_estimators=200,
                criterion="absolute_error",
                max_depth=cfg["max_depth"],
                min_samples_leaf=cfg["min_samples_leaf"],
                random_state=42,
                n_jobs=-1,
            )
            reg.fit(X_tr, u_tr)
            pred = np.asarray(reg.predict(X_va), dtype=float)
        else:
            reg = _make_tabpfn_regressor({"n_estimators": 8, "output_type": "median", "device": dev}, h=1)
            reg.fit(X_tr, u_tr)
            pred = np.asarray(reg.predict(X_va, output_type="median"), dtype=float)
            del reg
            if dev == "cuda":
                torch.cuda.empty_cache()
            time.sleep(0.05)
        # Cross-sectional zero-mean centering so Stage 2 cannot act as a free bias intercept
        return pred - float(np.mean(pred))

    cfg_grid = (
        [{"max_depth": int(d), "min_samples_leaf": int(lf)} for d in rf_depth_grid for lf in rf_leaf_grid]
        if learner == "rf"
        else [{"n_estimators": 8, "output_type": "median"}]
    )

    best_cfg = dict(cfg_grid[0])
    best_gamma = 0.0
    val_mase_base = float("nan")
    val_mase_best = float("inf")

    if 2020 in avail_origins and 2021 in avail_origins:
        cv_mode = "temporal_2020_to_2021"
        tr_cv = oof_m[(oof_m["origin_year"] == 2020) & (oof_m["h"] == 1)].reset_index(drop=True)
        va_blocks = [
            oof_m[(oof_m["origin_year"] == 2021) & (oof_m["h"] == 1)].reset_index(drop=True),
            oof_m[(oof_m["origin_year"] == 2020) & (oof_m["h"] == 2)].reset_index(drop=True),
        ]
        va_blocks = [b for b in va_blocks if len(b) > 0]
        X_tr_cv = tr_cv[stage2_cols].to_numpy(dtype=float)
        u_tr_cv = tr_cv["u_target"].to_numpy(dtype=float)

        # Compute baseline validation MASE (gamma = 0)
        base_bm = []
        for blk in va_blocks:
            y_sim = normalize_simplex_array(blk["y_pred_base"].to_numpy(dtype=float))
            base_bm.append(float(np.mean(np.abs(blk["y_true"].to_numpy(dtype=float) - y_sim) / blk["causal_scale"].to_numpy(dtype=float))))
        val_mase_base = float(np.mean(base_bm))
        if allow_zero_fallback:
            val_mase_best = val_mase_base
            best_gamma = 0.0

        for cfg in cfg_grid:
            raw_preds = [_fit_pred_raw(X_tr_cv, u_tr_cv, blk[stage2_cols].to_numpy(dtype=float), cfg) for blk in va_blocks]
            # Evaluate ascending gamma so ties prefer stronger shrinkage (smaller gamma)
            for g in sorted(cand_gammas):
                if g == 0.0:
                    continue
                b_mases = []
                for blk, u_va in zip(va_blocks, raw_preds):
                    y_corr = blk["y_pred_base"].to_numpy(dtype=float) + blk["h"].to_numpy(dtype=float) * blk["causal_scale"].to_numpy(dtype=float) * (g * u_va)
                    y_sim = normalize_simplex_array(y_corr)
                    b_mases.append(float(np.mean(np.abs(blk["y_true"].to_numpy(dtype=float) - y_sim) / blk["causal_scale"].to_numpy(dtype=float))))
                sc = float(np.mean(b_mases))
                if sc < val_mase_best - 1e-12:
                    val_mase_best = sc
                    best_gamma = g
                    best_cfg = dict(cfg)
    else:
        cv_mode = "5fold_cross_topic_2021"
        rng = np.random.default_rng(42)
        topics = np.array(sorted(oof_m["unique_id"].unique()))
        perm = rng.permutation(len(topics))
        fold_map = {str(topics[idx]): int(pos % 5) for pos, idx in enumerate(perm)}
        fold_ids = oof_m["unique_id"].map(fold_map).to_numpy(dtype=int)
        X_all_cv = oof_m[stage2_cols].to_numpy(dtype=float)
        u_all_cv = oof_m["u_target"].to_numpy(dtype=float)
        yb_all = oof_m["y_pred_base"].to_numpy(dtype=float)
        yt_all = oof_m["y_true"].to_numpy(dtype=float)
        sc_all = oof_m["causal_scale"].to_numpy(dtype=float)
        h_all = oof_m["h"].to_numpy(dtype=float)

        y_sim_b = normalize_simplex_array(yb_all)
        val_mase_base = float(np.mean(np.abs(yt_all - y_sim_b) / sc_all))
        if allow_zero_fallback:
            val_mase_best = val_mase_base
            best_gamma = 0.0

        for cfg in cfg_grid:
            u_oof_raw = np.zeros(len(oof_m), dtype=float)
            for k in range(5):
                tr_m, va_m = fold_ids != k, fold_ids == k
                u_oof_raw[va_m] = _fit_pred_raw(X_all_cv[tr_m], u_all_cv[tr_m], X_all_cv[va_m], cfg)
            u_oof_raw = u_oof_raw - float(np.mean(u_oof_raw))
            for g in sorted(cand_gammas):
                if g == 0.0:
                    continue
                y_corr = yb_all + h_all * sc_all * (g * u_oof_raw)
                y_sim = normalize_simplex_array(y_corr)
                sc = float(np.mean(np.abs(yt_all - y_sim) / sc_all))
                if sc < val_mase_best - 1e-12:
                    val_mase_best = sc
                    best_gamma = g
                    best_cfg = dict(cfg)

    # Final Stage-2 refit on all available causal OOF rows and single-origin test predict (292 rows)
    z_test = z_panel[z_panel["origin_year"] == 2022][["unique_id"] + stage2_cols].sort_values("unique_id").reset_index(drop=True)
    te = base_test_pred[base_test_pred["window"] == "full"].copy()

    if best_gamma == 0.0:
        u_map = {str(tk): 0.0 for tk in z_test["unique_id"].to_numpy()}
    else:
        u_292 = _fit_pred_raw(
            oof_m[stage2_cols].to_numpy(dtype=float),
            oof_m["u_target"].to_numpy(dtype=float),
            z_test[stage2_cols].to_numpy(dtype=float),
            best_cfg,
        )
        u_map = {str(tk): float(best_gamma * uv) for tk, uv in zip(z_test["unique_id"].to_numpy(), u_292)}

    u_hat_test = np.array([u_map[str(tk)] for tk in te["unique_id"].to_numpy()], dtype=float)
    s_test = np.array([test_scales[("full", str(tk))] for tk in te["unique_id"].to_numpy()], dtype=float)
    y_pred_corr_raw = te["y_pred"].to_numpy(dtype=float) + te["h"].to_numpy(dtype=float) * s_test * u_hat_test

    pred_in = pd.DataFrame({
        "window": "full",
        "model": model_name,
        "unique_id": te["unique_id"].astype(str).to_numpy(),
        "topic_name": te["topic_name"].to_numpy(),
        "subfield": te["subfield"].to_numpy(),
        "h": te["h"].to_numpy(dtype=int),
        "ds": te["ds"].to_numpy(dtype=int),
        "y_true": te["y_true"].to_numpy(dtype=float),
        "y_pred_raw": y_pred_corr_raw,
        "y_pred": np.clip(y_pred_corr_raw, 0.0, 1.0),
    })
    eval_df, per_topic_df, summary_df = evaluate_predictions(
        pred_in, panel=panel, feature_set=variant_tag, test_scales=test_scales
    )
    meta = {
        "model": model_name,
        "learner": learner,
        "variant": variant_tag,
        "cv_mode": cv_mode,
        "n_oof_rows": int(len(oof_m)),
        "best_gamma": float(best_gamma),
        "best_cfg": best_cfg,
        "val_mase_base": float(val_mase_base),
        "val_mase_best": float(val_mase_best),
        "selected_nonzero": bool(best_gamma > 0.0),
    }
    return eval_df, per_topic_df, summary_df, meta
