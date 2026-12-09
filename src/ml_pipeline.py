"""Shared causal forecasting pipeline for CS topic-share prediction (all 292 topics).

Pipeline structure:
  1. Configuration & Paths   : horizons, lags, calendar-aligned regimes, CV fold specs
  2. Panel Construction      : leading-zero trimming, raw lags (y_lag0..2), direct targets
  3. Causal MASE & CV Folds  : strictly causal in-sample scales & zero-leakage temporal CV
  4. Simplex & Evaluation    : non-negativity clipping + sum-to-1 normalization, MASE/RMSE/MAPE
  5. Statistical Testing     : paired Wilcoxon signed-rank tests with Holm-Bonferroni correction
  6. Visualizations          : diagnostics, Mean MASE charts, Wilcoxon heatmaps, Tier 2 & permutation plots

Supports all three experimental feature tiers:
  - Tier 1 (`ts_only`)  : strictly raw lagged topic shares
  - Tier 2 (`pub_venues`, `pub_maturity`, `pub_growth3`, `pub_bigplayer`, `pub_all`) : topic shares + publication covariates
  - Tier 3 (`ext_vars`) : topic shares + publication + external company covariates
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.stats import rankdata, wilcoxon


# =====================================================================
# 1. Configuration & Paths
# =====================================================================

TARGET_COL = "share"
HORIZON = 3
N_LAGS = 3
WINDOWS = ("emerging", "established", "full")
WINDOW_ORDER = pd.CategoricalDtype(categories=list(WINDOWS), ordered=True)

# Tier 2 publication-derived feature groups (strictly from publication_features.ipynb)
PUB_VENUES_COLS: list[str] = [
    "article_rel",
    "conference_rel",
    "preprint_rel",
    "other_rel",
]
PUB_MATURITY_COLS: list[str] = [
    "review_per_research",
    "book_rel",
    "dissertation_rel",
]
PUB_EXTRA_COLS: list[str] = [
    "growth3_soft",
    "bigplayer_rel",
]
PUB_ALL_COLS: list[str] = PUB_VENUES_COLS + PUB_MATURITY_COLS + PUB_EXTRA_COLS
PUB_MIX_COLS: list[str] = PUB_VENUES_COLS + PUB_MATURITY_COLS  # Alias for Tier 3 compatibility

# Tier 3 Swiss tech-company feature groups (from data/companies/company_features_2020_2025.parquet)
COMP_LEVEL_COLS: list[str] = [
    "log_cshare",
    "over_research",
    "log_soft_cshare",
]
COMP_ALL_COLS: list[str] = [
    "log_cshare",
    "over_research",
    "log_soft_cshare",
    "cshare_growth",
]

# Model family mapping and color palette for unified benchmark figures
FAMILY_MAP: dict[str, str] = {
    "Naive": "Baseline",
    "AutoETS": "Statistical",
    "Holt_Damped": "Statistical",
    "ARIMA": "Statistical",
    "HuberRidge": "Linear (Huber)",
    "RandomForest": "Tree (L1)",
    "XGBoost": "Tree (L1)",
    "LightGBM": "Tree (L1)",
    "TiDE": "Neural (Direct)",
    "TabPFN_v2": "Tabular FM",
    "Chronos3_Base": "TS FM",
}

FAMILY_COLORS: dict[str, str] = {
    "Baseline": "#7f7f7f",
    "Statistical": "#6baed6",
    "Linear (Huber)": "#fd8d3c",
    "Tree (L1)": "#41ab5d",
    "Neural (Direct)": "#d62728",
    "Tabular FM": "#9467bd",
    "TS FM": "#17becf",
}

# Strictly causal inner temporal backtesting folds inside each regime's training window.
# Zero calendar-year overlap between training targets (target_year <= vo) and validation targets.
CV_FOLD_SPECS: dict[str, list[tuple[int, list[int]]]] = {
    "emerging":    [(2005, [1, 2]), (2006, [1])],
    "established": [(2010, [1, 2, 3]), (2013, [1, 2, 3])],
    "full":        [(2016, [1, 2, 3]), (2019, [1, 2, 3])],
}


def find_project_root(start: Path | None = None) -> Path:
    """Locate the Technology-Forecasting project root containing `publications_data/`."""
    base = Path.cwd() if start is None else Path(start)
    candidates = [
        base,
        base.parent,
        base / "Technology-Forecasting",
        Path(__file__).resolve().parents[1],
    ]
    for cand in candidates:
        if (cand / "publications_data").exists():
            return cand
    raise FileNotFoundError("Could not locate 'publications_data' directory.")


def get_results_dir(feature_set: str = "ts_only", root: Path | None = None) -> Path:
    """Return `results/ml_share/<feature_set>/`, creating it if needed."""
    proj_root = find_project_root() if root is None else Path(root)
    out = proj_root / "results" / "ml_share" / feature_set
    out.mkdir(parents=True, exist_ok=True)
    return out


# =====================================================================
# 2. Panel Construction & Calendar-Aligned Regimes
# =====================================================================

def build_base_share_panel(
    data_path: Path | None = None,
    n_lags: int = N_LAGS,
    horizon: int = HORIZON,
    target_col: str = TARGET_COL,
) -> tuple[pd.DataFrame, list[str]]:
    """Load all 292 CS topics, trim leading zeros, and build strictly raw lag + direct target columns.

    Future feature tiers (`pub_vars`, `ext_vars`) can merge causal as-of-year-t features onto
    the returned `panel` by `["topic_key", "year"]` without altering row splits or targets.
    """
    if data_path is None:
        data_path = find_project_root() / "publications_data" / "topic_share_field_2000_2025.parquet"

    df = (
        pd.read_parquet(data_path)
        .sort_values(["topic_key", "year"])
        .reset_index(drop=True)
    )
    df["year"] = df["year"].astype(int)
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce").fillna(0.0).astype(float)

    chunks = []
    for _, grp in df.groupby("topic_key", sort=True):
        g = grp.sort_values("year").copy()
        y_raw = g[target_col].to_numpy(dtype=float)
        nz = np.flatnonzero(y_raw > 0)
        if len(nz) == 0:
            continue
        g = g.iloc[int(nz[0]):].reset_index(drop=True)
        y = g[target_col].to_numpy(dtype=float)
        yrs = g["year"].to_numpy(dtype=int)
        T = len(y)

        for lag in range(n_lags):
            g[f"y_lag{lag}"] = y if lag == 0 else np.r_[np.full(lag, np.nan), y[:-lag]]

        g["T_active"] = T
        g["idx_in_active"] = np.arange(T)

        for h in range(1, horizon + 1):
            g[f"y_t_plus_{h}"] = np.r_[y[h:], np.full(h, np.nan)]
            g[f"target_year_{h}"] = np.r_[yrs[h:], np.full(h, np.nan)]

        chunks.append(g)

    panel = pd.concat(chunks, ignore_index=True)
    panel["em_origin"] = (panel["T_active"] // 3) - 1
    panel["es_origin"] = ((2 * panel["T_active"]) // 3) - 1
    raw_lag_cols = [f"y_lag{lag}" for lag in range(n_lags)]
    return panel, raw_lag_cols


def attach_publication_features(
    panel: pd.DataFrame,
    pub_cols: Iterable[str],
    delta_cols: Iterable[str] = (),
    pub_path: Path | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Merge strictly causal publication features (and optional 1-year diffs `d1_*`) onto `panel`.

    1-year differences are computed on the complete annual (2000–2025) feature grid *before*
    merging onto `panel` so every difference is an exact calendar-year delta `x_t - x_{t-1}`.
    """
    if pub_path is None:
        pub_path = find_project_root() / "publications_data" / "features_from_publications_2000_2025.parquet"
    cols = list(pub_cols)
    d_src = list(delta_cols)
    read_cols = list(dict.fromkeys(cols + d_src))
    feat = pd.read_parquet(pub_path, columns=["topic_key", "year"] + read_cols)
    feat["year"] = feat["year"].astype(int)
    feat = feat.sort_values(["topic_key", "year"]).reset_index(drop=True)

    d_names: list[str] = []
    for c in d_src:
        dc = f"d1_{c}"
        feat[dc] = feat.groupby("topic_key", sort=False)[c].diff(1)
        d_names.append(dc)

    out_cols = cols + d_names
    drop_existing = [c for c in out_cols if c in panel.columns]
    base = panel.drop(columns=drop_existing) if drop_existing else panel
    merged = base.merge(feat[["topic_key", "year"] + out_cols], on=["topic_key", "year"], how="left", validate="one_to_one")
    return merged, out_cols


def attach_company_features(
    panel: pd.DataFrame,
    comp_cols: Iterable[str] = COMP_ALL_COLS,
    comp_path: Path | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Merge point-in-time Swiss tech-company features (`2020–2025`) onto `panel`."""
    if comp_path is None:
        comp_path = find_project_root() / "data" / "companies" / "company_features_2020_2025.parquet"
    cols = list(comp_cols)
    feat = pd.read_parquet(comp_path, columns=["topic_key", "year"] + cols)
    feat["year"] = feat["year"].astype(int)
    feat = feat.sort_values(["topic_key", "year"]).reset_index(drop=True)

    drop_existing = [c for c in cols if c in panel.columns]
    base = panel.drop(columns=drop_existing) if drop_existing else panel
    merged = base.merge(
        feat[["topic_key", "year"] + cols], on=["topic_key", "year"], how="left", validate="one_to_one"
    )
    return merged, cols


def attach_company_features_full_seq(
    panel: pd.DataFrame,
    comp_cols: Iterable[str] = COMP_LEVEL_COLS,
    comp_path: Path | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Attach company features for full-sequence (`2000–2025`) direct training with availability flag.

    Each company column is z-scored cross-sectionally within every year where it is observed
    (mean 0, std 1 across the 292 topics), missing pre-2020 (or 2020 `cshare_growth`) values
    are filled with `0.0`, and binary `company_data_available` (`1` for year >= 2020, else `0`)
    is appended. Zero future information is used at any year.
    """
    merged, cols = attach_company_features(panel, comp_cols=comp_cols, comp_path=comp_path)
    merged = merged.copy()
    merged["company_data_available"] = (merged["year"] >= 2020).astype(float)
    for c in cols:
        grp = merged.groupby("year")[c]
        mu = grp.transform("mean")
        sd = grp.transform("std").replace(0.0, 1.0)
        z = (merged[c] - mu) / sd
        merged[c] = z.fillna(0.0)
    return merged, cols + ["company_data_available"]


def get_regime_configs(
    panel: pd.DataFrame,
    windows: Iterable[str] = WINDOWS,
) -> list[tuple[str, pd.Series, int]]:
    """Return `(regime_name, test_origin_mask, global_train_cutoff_year)` for the requested regimes.

    All 292 CS topics are calendar-aligned to exact origin years (2007, 2016, 2022) so every
    forecast year (2008-2010, 2017-2019, 2023-2025) forms an exact 292-topic probability simplex.
    """
    all_cfgs = {
        "emerging":    ("emerging",    panel["year"] == 2007, 2007),
        "established": ("established", panel["year"] == 2016, 2016),
        "full":        ("full",        panel["year"] == 2022, 2022),
    }
    return [all_cfgs[w] for w in windows]


def normalize_simplex_array(y_pred: np.ndarray) -> np.ndarray:
    """Clip negative predictions to 0 and divide by cross-topic sum so shares sum to 1."""
    yc = np.maximum(0.0, np.asarray(y_pred, dtype=float))
    total = float(np.sum(yc))
    return yc / total if total > 0.0 else yc


def normalize_simplex_predictions(
    eval_df: pd.DataFrame,
    group_cols: tuple[str, ...] = ("feature_set", "window", "model", "ds"),
) -> pd.DataFrame:
    """Enforce simplex coherence: clip negative shares to 0, then divide by cross-topic sum.

    Preserves the pre-normalization forecast in `y_pred_raw` and writes the simplex-normalized
    forecast to `y_pred` (summing to 1.0 across all topics within each forecast year).
    """
    ev = eval_df.copy()
    if "y_pred_raw" not in ev.columns:
        ev["y_pred_raw"] = ev["y_pred"].astype(float)
    clipped = np.maximum(0.0, ev["y_pred_raw"].to_numpy(dtype=float))
    ev["_y_clipped"] = clipped
    gcols = [c for c in group_cols if c in ev.columns]
    grp_sum = ev.groupby(gcols, sort=False)["_y_clipped"].transform("sum").to_numpy(dtype=float)
    ev["y_pred"] = np.where(grp_sum > 0.0, clipped / grp_sum, clipped)
    return ev.drop(columns="_y_clipped")


# =====================================================================
# 3. Strictly Causal MASE Scaling & Temporal CV Folds
# =====================================================================

def compute_causal_topic_scales(
    panel: pd.DataFrame,
    cutoff_year: int,
    target_col: str = TARGET_COL,
) -> dict[str, float]:
    """Compute each topic's strictly causal in-sample 1-step Naive MAE up to `cutoff_year`.

    s_i(cutoff) = mean(|y_{i, tau} - y_{i, tau - 1}|) over topic i's active years <= cutoff_year.
    Standard MASE denominator (Hyndman & Koehler, 2006).
    """
    sub = panel[panel["year"] <= cutoff_year].sort_values(["topic_key", "year"])
    scales: dict[str, float] = {}
    for tk, grp in sub.groupby("topic_key", sort=False):
        y = grp[target_col].to_numpy(dtype=float)
        scales[str(tk)] = float(np.mean(np.abs(np.diff(y)))) if len(y) >= 2 else np.nan
    return scales


def compute_test_origin_scales(
    panel: pd.DataFrame,
    target_col: str = TARGET_COL,
) -> dict[tuple[str, str], float]:
    """Compute exact per-(window, topic_key) MASE denominator strictly up to each topic's test origin."""
    scales: dict[tuple[str, str], float] = {}
    for rname, test_mask, _ in get_regime_configs(panel):
        origins = panel.loc[test_mask, ["topic_key", "year"]].set_index("topic_key")["year"].to_dict()
        for tk, origin_yr in origins.items():
            sub = panel[(panel["topic_key"] == tk) & (panel["year"] <= int(origin_yr))].sort_values("year")
            y = sub[target_col].to_numpy(dtype=float)
            scales[(rname, str(tk))] = float(np.mean(np.abs(np.diff(y)))) if len(y) >= 2 else np.nan
    return scales


def summarize_panel_regimes(
    panel: pd.DataFrame,
    feature_cols: list[str],
    horizon: int = HORIZON,
    drop_na_features: bool = True,
    windows: Iterable[str] = WINDOWS,
) -> None:
    """Print topic count, feature count, training sample sizes, and zero-target checks per regime."""
    print(f"Total CS topics: {panel['topic_key'].nunique()} | Features ({len(feature_cols)}): {feature_cols}")
    for rname, test_mask, global_cutoff in get_regime_configs(panel, windows=windows):
        te = panel[test_mask]
        feat_ok = panel[feature_cols].notna().all(axis=1) if drop_na_features else pd.Series(True, index=panel.index)
        tr_counts = [
            int(((panel[f"target_year_{h}"] <= global_cutoff) & feat_ok & panel[f"y_t_plus_{h}"].notna()).sum())
            for h in range(1, horizon + 1)
        ]
        zero_te = sum(int((te[f"y_t_plus_{h}"] == 0).sum()) for h in range(1, horizon + 1))
        print(
            f"[{rname.upper():11s}] test_topics={len(te)} | global_train_cutoff={global_cutoff} | "
            f"train_rows(h=1..{horizon})={tr_counts} | zero_y_true_in_test={zero_te}"
        )


def val_topic_metrics(
    y_true_arr: np.ndarray,
    y_pred_arr: np.ndarray,
    tk_arr: np.ndarray,
    scale_arr: np.ndarray,
    normalize_simplex: bool = True,
) -> dict[str, float]:
    """Compute per-topic validation MASE (mean/median), MAPE (mean/median), and RMSE (mean).

    When `normalize_simplex=True` (default), clips negative predictions to 0 and rescales each
    cross-sectional horizon slice across topics to sum to 1 before scoring.
    """
    dfv = pd.DataFrame({"tk": tk_arr, "yt": y_true_arr, "yp": y_pred_arr})
    if normalize_simplex:
        dfv["_h_slot"] = dfv.groupby("tk", sort=False).cumcount()
        clipped = np.maximum(0.0, dfv["yp"].to_numpy(dtype=float))
        dfv["_yc"] = clipped
        grp_sum = dfv.groupby("_h_slot", sort=False)["_yc"].transform("sum").to_numpy(dtype=float)
        dfv["yp"] = np.where(grp_sum > 0.0, clipped / grp_sum, clipped)
        dfv = dfv.drop(columns=["_h_slot", "_yc"])

    dfv["ae"] = np.abs(dfv["yt"] - dfv["yp"])
    dfv["mase_pt"] = np.where(scale_arr > 0, dfv["ae"] / scale_arr, np.nan)
    dfv["ape"] = np.where(dfv["yt"] > 0, 100.0 * dfv["ae"] / dfv["yt"], np.nan)
    dfv["sq"] = (dfv["yt"] - dfv["yp"]) ** 2

    pt = dfv.groupby("tk").agg(
        mase=("mase_pt", "mean"),
        mape=("ape", "mean"),
        mse=("sq", "mean"),
    )
    return {
        "mase_mean": float(pt["mase"].mean()),
        "mase_median": float(pt["mase"].median()),
        "mape_median": float(pt["mape"].median()),
        "mape_mean": float(pt["mape"].mean()),
        "rmse_mean": float(np.sqrt(pt["mse"]).mean()),
    }


def build_temporal_cv_folds(
    panel: pd.DataFrame,
    feature_cols: list[str],
    drop_na_features: bool = True,
    fold_specs: dict[str, list[tuple[int, list[int]]]] | None = None,
    windows: Iterable[str] = WINDOWS,
) -> dict[str, list[dict[int, dict[str, np.ndarray]]]]:
    """Precompute strictly causal temporal backtesting CV folds for the requested regimes.

    For each validation origin `vo` and horizon `h`:
      - Train rows strictly satisfy `target_year_h <= vo` (zero calendar leakage).
      - Validation rows are at origin `year == vo` predicting `target_year_h = vo + h`.
      - Validation MASE denominators (`s_va`) are computed strictly from `year <= vo`.
    """
    specs = CV_FOLD_SPECS if fold_specs is None else fold_specs
    feat_ok = panel[feature_cols].notna().all(axis=1) if drop_na_features else pd.Series(True, index=panel.index)
    out: dict[str, list[dict[int, dict[str, np.ndarray]]]] = {}

    for rname in windows:
        folds = []
        for vo, horizons in specs[rname]:
            scale_map = compute_causal_topic_scales(panel, cutoff_year=vo)
            va_s = panel[(panel["year"] == vo) & feat_ok]
            X_va = va_s[feature_cols].to_numpy(dtype=float)
            tk_va = va_s["topic_key"].to_numpy()
            s_va = np.array([scale_map[str(tk)] for tk in tk_va], dtype=float)

            fold_h = {}
            for h in horizons:
                m = (panel[f"target_year_{h}"] <= vo) & feat_ok & panel[f"y_t_plus_{h}"].notna()
                tr_s = panel[m]
                fold_h[h] = {
                    "X_tr": tr_s[feature_cols].to_numpy(dtype=float),
                    "y_tr": tr_s[f"y_t_plus_{h}"].to_numpy(dtype=float),
                    "X_va": X_va,
                    "y_va": va_s[f"y_t_plus_{h}"].to_numpy(dtype=float),
                    "tk_va": tk_va,
                    "s_va": s_va,
                }
            folds.append(fold_h)
        out[rname] = folds
    return out


def evaluate_predictions(
    eval_df: pd.DataFrame,
    panel: pd.DataFrame | None = None,
    feature_set: str = "ts_only",
    test_scales: dict[tuple[str, str], float] | None = None,
    normalize_simplex: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute per-topic and summary MASE / RMSE / MAPE tables across regimes and models.

    When `normalize_simplex=True` (default), clips negative forecasts to 0 and normalizes each
    `(feature_set, window, model, ds)` slice so predicted shares across all 292 topics sum to 1.
    """
    ev = eval_df.copy()
    if "feature_set" not in ev.columns:
        ev["feature_set"] = feature_set
    if normalize_simplex:
        ev = normalize_simplex_predictions(ev)
    elif "y_pred_raw" not in ev.columns:
        ev["y_pred_raw"] = ev["y_pred"].astype(float)
    ev["abs_err"] = np.abs(ev["y_true"] - ev["y_pred"])
    ev["sq_err"] = (ev["y_true"] - ev["y_pred"]) ** 2
    ev["ape"] = np.where(ev["y_true"] > 0, 100.0 * ev["abs_err"] / ev["y_true"], np.nan)

    if test_scales is None and panel is not None:
        test_scales = compute_test_origin_scales(panel)

    if test_scales is not None:
        ev["scale"] = [test_scales.get((str(w), str(u)), np.nan) for w, u in zip(ev["window"], ev["unique_id"])]
        ev["mase_pt"] = np.where(ev["scale"] > 0, ev["abs_err"] / ev["scale"], np.nan)
    elif "mase_pt" not in ev.columns:
        ev["mase_pt"] = np.nan

    per_topic = (
        ev.groupby(["feature_set", "window", "model", "unique_id", "topic_name", "subfield"], as_index=False)
        .agg(
            mase=("mase_pt", "mean"),
            mae=("abs_err", "mean"),
            mse=("sq_err", "mean"),
            mape=("ape", "mean"),
        )
    )
    per_topic["rmse"] = np.sqrt(per_topic["mse"])
    per_topic = per_topic.drop(columns="mse")

    summary = (
        per_topic.groupby(["feature_set", "window", "model"], as_index=False)
        .agg(
            n_topics=("unique_id", "count"),
            mase_mean=("mase", "mean"),
            mase_median=("mase", "median"),
            rmse_mean=("rmse", "mean"),
            rmse_median=("rmse", "median"),
            mape_mean=("mape", "mean"),
            mape_median=("mape", "median"),
        )
    )
    summary["window"] = summary["window"].astype(WINDOW_ORDER)
    summary = summary.sort_values(["window", "mase_mean", "mase_median"]).reset_index(drop=True)
    return ev, per_topic, summary


def compute_naive_baseline(
    panel: pd.DataFrame,
    feature_set: str = "ts_only",
    horizon: int = HORIZON,
    test_scales: dict[tuple[str, str], float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute the persistence (Naive: y_hat_{t+h} = y_t) baseline on all 292 topics across regimes."""
    rows = []
    for rname, test_mask, _ in get_regime_configs(panel):
        test_df = panel[test_mask]
        y_origin = test_df["y_lag0"].to_numpy(dtype=float)
        for h in range(1, horizon + 1):
            y_true = test_df[f"y_t_plus_{h}"].to_numpy(dtype=float)
            t_years = test_df[f"target_year_{h}"].to_numpy(dtype=int)
            for tk, tname, sf_name, ds, yt, yn in zip(
                test_df["topic_key"],
                test_df["topic_name"],
                test_df["subfield"],
                t_years,
                y_true,
                y_origin,
            ):
                rows.append({
                    "feature_set": feature_set,
                    "window": rname,
                    "model": "Naive",
                    "unique_id": tk,
                    "topic_name": tname,
                    "subfield": sf_name,
                    "h": h,
                    "ds": int(ds),
                    "y_true": float(yt),
                    "y_pred": float(yn),
                })
    return evaluate_predictions(pd.DataFrame(rows), panel=panel, feature_set=feature_set, test_scales=test_scales)


def refit_and_evaluate_direct(
    panel: pd.DataFrame,
    feature_cols: list[str],
    model_name: str,
    fit_predict_fn: Callable[[np.ndarray, np.ndarray, np.ndarray, dict, int], tuple[np.ndarray, np.ndarray]],
    best_params_by_regime: dict[str, dict],
    feature_set: str = "ts_only",
    horizon: int = HORIZON,
    drop_na_features: bool = True,
    clip_bounds: tuple[float, float] = (0.0, 1.0),
    test_scales: dict[tuple[str, str], float] | None = None,
    windows: Iterable[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Refit direct multi-horizon models on each regime's full causal training pool and score untouched tests.

    `fit_predict_fn(X_tr, y_tr, X_te, params, h)` must return `(y_hat, feature_importances)`.
    """
    rows = []
    imp_by_regime: dict[str, pd.Series] = {}
    feat_ok = panel[feature_cols].notna().all(axis=1) if drop_na_features else pd.Series(True, index=panel.index)
    if test_scales is None:
        test_scales = compute_test_origin_scales(panel)
    eval_windows = list(best_params_by_regime.keys()) if windows is None else list(windows)

    for rname, test_mask, global_cutoff in get_regime_configs(panel, windows=eval_windows):
        test_df = panel[test_mask].copy()
        if drop_na_features:
            assert test_df[feature_cols].notna().all().all(), f"Missing features in {rname} test set!"
        X_te = test_df[feature_cols].to_numpy(dtype=float)
        imp_accum = np.zeros(len(feature_cols), dtype=float)
        params = best_params_by_regime[rname]

        for h in range(1, horizon + 1):
            tr_mask = (
                (panel[f"target_year_{h}"] <= global_cutoff)
                & feat_ok
                & panel[f"y_t_plus_{h}"].notna()
            )
            tr_df = panel[tr_mask]
            X_tr = tr_df[feature_cols].to_numpy(dtype=float)
            y_tr = tr_df[f"y_t_plus_{h}"].to_numpy(dtype=float)

            y_hat_raw, feat_imp = fit_predict_fn(X_tr, y_tr, X_te, params, h)
            y_hat_raw_arr = np.asarray(y_hat_raw, dtype=float)
            y_hat = np.clip(y_hat_raw_arr, clip_bounds[0], clip_bounds[1])
            imp_accum += np.asarray(feat_imp, dtype=float) / horizon

            y_true = test_df[f"y_t_plus_{h}"].to_numpy(dtype=float)
            t_years = test_df[f"target_year_{h}"].to_numpy(dtype=int)

            for tk, tname, sf_name, ds, yt, yhr, yh in zip(
                test_df["topic_key"],
                test_df["topic_name"],
                test_df["subfield"],
                t_years,
                y_true,
                y_hat_raw_arr,
                y_hat,
            ):
                rows.append({
                    "feature_set": feature_set,
                    "window": rname,
                    "model": model_name,
                    "unique_id": tk,
                    "topic_name": tname,
                    "subfield": sf_name,
                    "h": h,
                    "ds": int(ds),
                    "y_true": float(yt),
                    "y_pred_raw": float(yhr),
                    "y_pred": float(yh),
                })

        imp_by_regime[rname] = pd.Series(imp_accum, index=feature_cols)

    eval_df, per_topic, summary_all = evaluate_predictions(
        pd.DataFrame(rows), panel=panel, feature_set=feature_set, test_scales=test_scales
    )
    imp_df = pd.DataFrame(imp_by_regime)
    imp_df["mean_imp"] = imp_df.mean(axis=1)
    return eval_df, per_topic, summary_all, imp_df


def compute_win_rate_vs_naive(
    model_per_topic: pd.DataFrame,
    naive_per_topic: pd.DataFrame,
    metric: str = "mase",
    windows: Iterable[str] | None = None,
) -> dict[str, float]:
    """Return % of topics per regime where the model strictly beats Naive on `metric`."""
    merged = model_per_topic[["window", "unique_id", metric]].merge(
        naive_per_topic[["window", "unique_id", metric]],
        on=["window", "unique_id"],
        suffixes=("_m", "_nv"),
    )
    use_windows = [w for w in WINDOWS if w in set(merged["window"])] if windows is None else list(windows)
    out = {}
    for rname in use_windows:
        sub = merged[merged["window"] == rname]
        out[rname] = float(100.0 * (sub[f"{metric}_m"] < sub[f"{metric}_nv"]).mean())
    return out


def format_summary_table(df_in: pd.DataFrame) -> pd.DataFrame:
    """Format MASE (3 decimals), share RMSE (6 decimals), and MAPE (2 decimals) cleanly."""
    out = df_in.copy()
    for col in ("mase_mean", "mase_median", "val_mase_mean", "val_mase_median", "rel_mase_mean"):
        if col in out.columns:
            out[col] = out[col].map(lambda v: f"{v:.3f}" if pd.notna(v) else "—")
    for col in ("rmse_mean", "rmse_median", "val_rmse_mean"):
        if col in out.columns:
            out[col] = out[col].map(lambda v: f"{v:.6f}" if pd.notna(v) else "—")
    for col in ("mape_mean", "mape_median", "val_mape_median", "val_mape_mean", "win_rate_pct"):
        if col in out.columns:
            out[col] = out[col].map(lambda v: f"{v:.2f}" if pd.notna(v) else "—")
    return out


def build_292_comparison(summaries: Iterable[pd.DataFrame], sort_by: str = "mase_mean") -> pd.DataFrame:
    """Combine all-292 summary tables sorted by regime and `sort_by` (default: MASE mean)."""
    base_cols = ["window", "model", "n_topics", "mase_mean", "mase_median", "rmse_mean", "rmse_median", "mape_mean", "mape_median"]
    frames = [s[[c for c in base_cols if c in s.columns]].copy() for s in summaries]
    out = pd.concat(frames, ignore_index=True)
    out["window"] = out["window"].astype(WINDOW_ORDER)
    return out.sort_values(["window", sort_by, "mase_median"]).reset_index(drop=True)


# =====================================================================
# 6. Diagnostic & Summary Visualizations
# =====================================================================

def plot_model_diagnostics(
    eval_df: pd.DataFrame,
    per_topic_df: pd.DataFrame,
    naive_eval_df: pd.DataFrame,
    naive_per_topic_df: pd.DataFrame,
    panel: pd.DataFrame,
    model_label: str,
    save_path: Path,
    title: str | None = None,
    rank_by: str = "mase",
    target_col: str = TARGET_COL,
) -> Path:
    """Save a 3x3 Best / Median / Worst actual-vs-predicted diagnostic figure across all 3 regimes."""
    fig, axes = plt.subplots(len(WINDOWS), 3, figsize=(16, 4.0 * len(WINDOWS)), constrained_layout=True)

    for row_idx, (rname, _, _) in enumerate(get_regime_configs(panel)):
        sub_m = per_topic_df[per_topic_df["window"] == rname].sort_values(rank_by).reset_index(drop=True)
        picks = [
            ("Best", sub_m.iloc[0]),
            ("Median", sub_m.iloc[len(sub_m) // 2]),
            ("Worst", sub_m.iloc[-1]),
        ]
        for col_idx, (label, info) in enumerate(picks):
            ax = axes[row_idx, col_idx]
            uid = info["unique_id"]
            te_m = eval_df[(eval_df["window"] == rname) & (eval_df["unique_id"] == uid)].sort_values("ds")
            te_nv = naive_eval_df[(naive_eval_df["window"] == rname) & (naive_eval_df["unique_id"] == uid)].sort_values("ds")
            origin_yr = int(te_m["ds"].min()) - 1
            tr = panel[(panel["topic_key"] == uid) & (panel["year"] <= origin_yr)].sort_values("year")
            nv_row = naive_per_topic_df.loc[
                (naive_per_topic_df["window"] == rname) & (naive_per_topic_df["unique_id"] == uid)
            ].iloc[0]

            ax.plot(tr["year"], tr[target_col] * 100.0, "o-", color="#1f77b4", label="Train (actual)")
            ax.plot(te_m["ds"], te_m["y_true"] * 100.0, "o-", color="#2ca02c", label="Test (actual)")
            ax.plot(te_m["ds"], te_m["y_pred"] * 100.0, "s-", color="#d62728", label=model_label)
            ax.plot(te_nv["ds"], te_nv["y_pred"] * 100.0, "^:", color="#7f7f7f", alpha=0.85, label="Naive")
            ax.axvline(origin_yr + 0.5, color="gray", linestyle=":", alpha=0.8)

            title_name = info["topic_name"] if len(info["topic_name"]) <= 36 else info["topic_name"][:33] + "..."
            ax.set_title(
                f"{rname.capitalize()} — {label} ({info['subfield'][:18]})\n{title_name}\n"
                f"MASE={info['mase']:.2f} (Naive {nv_row['mase']:.2f}) | MAPE={info['mape']:.1f}%",
                fontsize=8.6,
            )
            ax.set_xlabel("Year")
            ax.set_ylabel("Topic Share (% of CS field)")
            ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
            ax.grid(alpha=0.3)
            if row_idx == 0 and col_idx == 0:
                ax.legend(fontsize=7.8)

    fig.suptitle(
        title or f"Global {model_label} (L1, All 292 CS Topics) — Best / Median / Worst Diagnostics (by MASE)",
        fontsize=12.5,
        fontweight="bold",
    )
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


# =====================================================================
# Formal Statistical Testing: Paired Wilcoxon Signed-Rank Test Suite
# =====================================================================

def _holm_bonferroni(pvals: np.ndarray) -> np.ndarray:
    """Step-down Holm-Bonferroni adjusted p-values (exact, NaN-safe)."""
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan, dtype=float)
    valid = np.isfinite(p)
    m = int(valid.sum())
    if m == 0:
        return out
    pv = p[valid]
    order = np.argsort(pv)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pv[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    out[valid] = adj
    return out


def _sig_stars(p: float, alpha: float = 0.05) -> str:
    if not np.isfinite(p):
        return "—"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    if alpha >= 0.10 and p < 0.10:
        return "†"
    return "ns"


def _paired_wilcoxon_stats(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Two-sided paired Wilcoxon signed-rank stats for `diff = a - b` (negative => a better than b)."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    valid = np.isfinite(diff)
    diff = diff[valid]
    n = int(len(diff))
    if n == 0:
        return {
            "n_topics": 0,
            "mean_diff": np.nan,
            "median_diff": np.nan,
            "win_rate_pct": np.nan,
            "wilcoxon_stat": np.nan,
            "p_raw": np.nan,
        }
    nz = diff[diff != 0.0]
    if len(nz) == 0:
        stat, pval, r_rb = 0.0, 1.0, 0.0
    else:
        res = wilcoxon(nz, alternative="two-sided", method="auto")
        stat, pval = float(res.statistic), float(res.pvalue)
        ranks = rankdata(np.abs(nz))
        w_neg = float(ranks[nz < 0.0].sum())
        w_pos = float(ranks[nz > 0.0].sum())
        r_rb = (w_neg - w_pos) / (w_neg + w_pos)  # > 0 => model a has lower error than b
    return {
        "n_topics": n,
        "mean_diff": float(np.mean(diff)),
        "median_diff": float(np.median(diff)),
        "win_rate_pct": float(100.0 * np.mean(diff < 0.0)),
        "rank_biserial": float(r_rb),
        "wilcoxon_stat": stat,
        "p_raw": pval,
    }


def wilcoxon_vs_reference(
    per_topic_df: pd.DataFrame,
    ref_model: str = "Naive",
    metric: str = "mase",
    windows: Iterable[str] = WINDOWS,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Paired two-sided Wilcoxon signed-rank test of every model against `ref_model` per regime.

    Negative `median_diff` / `mean_diff` indicates the model achieves LOWER error than `ref_model`.
    Applies Holm-Bonferroni correction across all candidate models within each regime.
    """
    rows = []
    for w in windows:
        sub = per_topic_df[per_topic_df["window"] == w]
        piv = sub.pivot(index="unique_id", columns="model", values=metric)
        if ref_model not in piv.columns:
            continue
        ref_vals = piv[ref_model]
        ref_mean = float(ref_vals.mean())
        w_rows = []
        for m in piv.columns:
            if m == ref_model:
                continue
            pair = piv[[m, ref_model]].dropna()
            st = _paired_wilcoxon_stats(pair[m].to_numpy(), pair[ref_model].to_numpy())
            model_mean = float(pair[m].mean())
            w_rows.append({
                "window": w,
                "ref_model": ref_model,
                "model": m,
                f"{metric}_mean": model_mean,
                f"ref_{metric}_mean": ref_mean,
                **st,
                "direction": "Better" if st["rank_biserial"] > 0 else ("Worse" if st["rank_biserial"] < 0 else "Tie"),
            })
        w_df = pd.DataFrame(w_rows).sort_values(f"{metric}_mean").reset_index(drop=True)
        w_df["p_holm"] = _holm_bonferroni(w_df["p_raw"].to_numpy())
        w_df["sig_raw"] = w_df["p_raw"].map(lambda p: _sig_stars(p, alpha=alpha))
        w_df["sig_holm"] = w_df["p_holm"].map(lambda p: _sig_stars(p, alpha=alpha))
        rows.append(w_df)
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    out["window"] = out["window"].astype(WINDOW_ORDER)
    return out.sort_values(["window", f"{metric}_mean"]).reset_index(drop=True)


def wilcoxon_vs_best(
    per_topic_df: pd.DataFrame,
    metric: str = "mase",
    windows: Iterable[str] = WINDOWS,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Paired two-sided Wilcoxon signed-rank test of the #1 model (lowest mean) vs all others per regime."""
    frames = []
    for w in windows:
        sub = per_topic_df[per_topic_df["window"] == w]
        means = sub.groupby("model")[metric].mean().sort_values()
        best_model = str(means.index[0])
        frames.append(wilcoxon_vs_reference(sub, ref_model=best_model, metric=metric, windows=[w], alpha=alpha))
    out = pd.concat(frames, ignore_index=True)
    out["window"] = out["window"].astype(WINDOW_ORDER)
    return out.sort_values(["window", f"{metric}_mean"]).reset_index(drop=True)


def wilcoxon_pairwise_matrix(
    per_topic_df: pd.DataFrame,
    metric: str = "mase",
    windows: Iterable[str] = WINDOWS,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """All unordered pairwise two-sided Wilcoxon signed-rank tests per regime with Holm-Bonferroni adjustment."""
    frames = []
    for w in windows:
        sub = per_topic_df[per_topic_df["window"] == w]
        piv = sub.pivot(index="unique_id", columns="model", values=metric)
        models = piv.mean().sort_values().index.tolist()
        w_rows = []
        for i, ma in enumerate(models):
            for mb in models[i + 1 :]:
                pair = piv[[ma, mb]].dropna()
                st = _paired_wilcoxon_stats(pair[ma].to_numpy(), pair[mb].to_numpy())
                w_rows.append({
                    "window": w,
                    "model_a": ma,
                    "model_b": mb,
                    "mean_a": float(pair[ma].mean()),
                    "mean_b": float(pair[mb].mean()),
                    **st,
                })
        w_df = pd.DataFrame(w_rows)
        w_df["p_holm"] = _holm_bonferroni(w_df["p_raw"].to_numpy())
        w_df["sig_raw"] = w_df["p_raw"].map(lambda p: _sig_stars(p, alpha=alpha))
        w_df["sig_holm"] = w_df["p_holm"].map(lambda p: _sig_stars(p, alpha=alpha))
        frames.append(w_df)
    out = pd.concat(frames, ignore_index=True)
    out["window"] = out["window"].astype(WINDOW_ORDER)
    return out


def wilcoxon_tier_comparison(
    tier_pt: pd.DataFrame,
    base_pt: pd.DataFrame,
    metric: str = "mase",
    windows: Iterable[str] = WINDOWS,
    alpha: float = 0.10,
) -> pd.DataFrame:
    """Paired two-sided Wilcoxon test of each model in `tier_pt` vs. the same model in `base_pt`.

    Negative `mean_diff` / `median_diff` and positive `rank_biserial` mean the new tier IMPROVED
    the model relative to the base tier (lower error).
    """
    common_models = sorted(set(tier_pt["model"]).intersection(set(base_pt["model"])))
    frames = []
    for w in windows:
        w_rows = []
        for m in common_models:
            t_sub = tier_pt[(tier_pt["window"] == w) & (tier_pt["model"] == m)][["unique_id", metric]]
            b_sub = base_pt[(base_pt["window"] == w) & (base_pt["model"] == m)][["unique_id", metric]]
            pair = t_sub.merge(b_sub, on="unique_id", suffixes=("_tier", "_base")).dropna()
            if len(pair) == 0:
                continue
            st = _paired_wilcoxon_stats(pair[f"{metric}_tier"].to_numpy(), pair[f"{metric}_base"].to_numpy())
            w_rows.append({
                "window": w,
                "model": m,
                f"{metric}_base": float(pair[f"{metric}_base"].mean()),
                f"{metric}_tier": float(pair[f"{metric}_tier"].mean()),
                **st,
                "direction": "Improved" if st["rank_biserial"] > 0 else ("Worse" if st["rank_biserial"] < 0 else "Tie"),
            })
        if w_rows:
            w_df = pd.DataFrame(w_rows).sort_values("mean_diff").reset_index(drop=True)
            w_df["p_holm"] = _holm_bonferroni(w_df["p_raw"].to_numpy())
            w_df["sig_raw"] = w_df["p_raw"].map(lambda p: _sig_stars(p, alpha=alpha))
            w_df["sig_holm"] = w_df["p_holm"].map(lambda p: _sig_stars(p, alpha=alpha))
            frames.append(w_df)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out["window"] = out["window"].astype(WINDOW_ORDER)
    return out.sort_values(["window", "mean_diff"]).reset_index(drop=True)


def plot_all_models_mase_comparison(
    summary_df: pd.DataFrame,
    wilcox_naive_df: pd.DataFrame,
    save_path: Path,
    title: str | None = None,
    alpha: float = 0.05,
    windows: Iterable[str] | None = None,
) -> Path:
    """Plot a multi-panel Mean MASE bar chart with Holm-Bonferroni significance stars vs. Naive."""
    sig_map = {
        (str(r["window"]), str(r["model"])): (str(r["sig_holm"]), str(r["direction"]))
        for _, r in wilcox_naive_df.iterrows()
    }
    titles = {
        "emerging": "Emerging (2008–2010, n=292)",
        "established": "Established (2017–2019, n=292)",
        "full": "Full (2023–2025, n=292)",
    }

    df_plot = summary_df.copy()
    if "family" not in df_plot.columns:
        df_plot["family"] = df_plot["model"].map(FAMILY_MAP).fillna("Other")
    use_windows = [w for w in WINDOWS if w in set(df_plot["window"].astype(str))] if windows is None else list(windows)

    fig, axes = plt.subplots(1, len(use_windows), figsize=(6.5 * len(use_windows), 6.2), constrained_layout=True)
    axes = np.atleast_1d(axes)

    for ax, w in zip(axes, use_windows):
        sub = df_plot[df_plot["window"] == w].sort_values("mase_mean", ascending=False).reset_index(drop=True)
        naive_val = float(sub.loc[sub["model"] == "Naive", "mase_mean"].iloc[0])
        colors = [FAMILY_COLORS.get(f, "#888888") for f in sub["family"]]
        y_pos = np.arange(len(sub))

        ax.barh(y_pos, sub["mase_mean"], color=colors, edgecolor="#333333", linewidth=0.55, alpha=0.90, height=0.68, zorder=2)
        ax.axvline(naive_val, color="#222222", linestyle="--", linewidth=1.25, alpha=0.80, zorder=1)

        xmax = float(sub["mase_mean"].max())
        pad = xmax * 0.018
        for idx, row in sub.iterrows():
            m = str(row["model"])
            val = float(row["mase_mean"])
            if m == "Naive":
                lbl, tcol = f"{val:.3f} (ref)", "#333333"
            else:
                star, direction = sig_map.get((w, m), ("ns", "Tie"))
                if star == "ns":
                    lbl, tcol = f"{val:.3f}", "#222222"
                elif direction == "Better":
                    lbl, tcol = f"{val:.3f} {star}", "#1b7837"
                else:
                    lbl, tcol = f"{val:.3f} {star}", "#b2182b"

            # Keep label inside the bar when it would cross the dashed Naive reference line
            if val < naive_val and (naive_val - val) < xmax * 0.16:
                ax.text(
                    val - pad, idx, lbl, va="center", ha="right",
                    fontsize=8.4, fontweight="bold" if tcol != "#222222" else "normal",
                    color="white", zorder=4,
                )
            else:
                ax.text(
                    val + pad, idx, lbl, va="center", ha="left",
                    fontsize=8.4, fontweight="bold" if tcol != "#222222" else "normal",
                    color=tcol, zorder=4,
                )

        ax.set_yticks(y_pos)
        ax.set_yticklabels(sub["model"], fontsize=9.4)
        ax.set_xlim(0, xmax * 1.24)
        ax.set_xlabel("Mean MASE (lower is better)", fontsize=9.8)
        ax.set_title(titles[w], fontsize=11.4, fontweight="bold", pad=8)
        ax.grid(axis="x", alpha=0.3, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    present_fams = [fam for fam in FAMILY_COLORS if fam in set(df_plot["family"])]
    legend_handles = [
        Patch(facecolor=FAMILY_COLORS[fam], edgecolor="#333333", alpha=0.90, label=fam)
        for fam in present_fams
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 1.055),
        ncol=len(present_fams), frameon=False, fontsize=9.0,
    )
    sig_legend = (
        "† p<0.10, * p<0.05, ** p<0.01, *** p<0.001"
        if alpha >= 0.10
        else "* p<0.05, ** p<0.01, *** p<0.001"
    )
    fig.suptitle(
        title or (
            "Tier 1 (ts_only) Simplex-Normalized Benchmark — All 292 CS Topics\n"
            f"(Stars vs. Naive via Paired Wilcoxon Signed-Rank Test, Holm–Bonferroni: {sig_legend}; green=better, red=worse)"
        ),
        fontsize=12.0, fontweight="bold", y=1.12,
    )
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_wilcoxon_pairwise_heatmap(
    per_topic_df: pd.DataFrame,
    pairwise_df: pd.DataFrame,
    save_path: Path,
    metric: str = "mase",
    title: str | None = None,
    use_holm: bool = True,
    alpha: float = 0.05,
    windows: Iterable[str] | None = None,
) -> Path:
    """Plot a 3-panel pairwise Wilcoxon significance heatmap (row model vs column model).

    Cells are colored by direction & significance level (green = row significantly better than col,
    red = row significantly worse than col, light gray = not significant after correction), annotated
    with significance stars (`***`, `**`, `*`, and `†` when `alpha >= 0.10`).
    """
    p_col = "p_holm" if use_holm else "p_raw"
    include_p10 = alpha >= 0.10
    if include_p10:
        # Discrete codes: -4..-1 (worse), 0 (ns), +1..+4 (better), +5 (diag)
        cmap = ListedColormap([
            "#b2182b",  # -4: worse p < 0.001
            "#ef8a62",  # -3: worse p < 0.01
            "#fddbc7",  # -2: worse p < 0.05
            "#fef0d9",  # -1: worse p < 0.10
            "#f0f0f0",  #  0: ns
            "#edf8e9",  # +1: better p < 0.10
            "#bae4b3",  # +2: better p < 0.05
            "#74c476",  # +3: better p < 0.01
            "#1b7837",  # +4: better p < 0.001
            "#ffffff",  # +5: diagonal
        ])
        offset, diag_code, vmax = 4, 5, 9
    else:
        # Discrete codes: -3..-1 (row significantly worse), 0 (ns), +1..+3 (row significantly better), 4 (diag)
        cmap = ListedColormap([
            "#b2182b",  # -3: worse p < 0.001
            "#ef8a62",  # -2: worse p < 0.01
            "#fddbc7",  # -1: worse p < 0.05
            "#f0f0f0",  #  0: ns
            "#d9f0d3",  # +1: better p < 0.05
            "#7fbf7b",  # +2: better p < 0.01
            "#1b7837",  # +3: better p < 0.001
            "#ffffff",  # +4: diagonal
        ])
        offset, diag_code, vmax = 3, 4, 7

    use_windows = [w for w in WINDOWS if w in set(per_topic_df["window"].astype(str))] if windows is None else list(windows)
    fig, axes = plt.subplots(1, len(use_windows), figsize=(7.2 * len(use_windows), 7.2), constrained_layout=True)
    axes = np.atleast_1d(axes)
    regime_titles = {
        "emerging": "Emerging (2008–2010, n=292)",
        "established": "Established (2017–2019, n=292)",
        "full": "Full (2023–2025, n=292)",
    }

    for ax, w in zip(axes, use_windows):
        sub = per_topic_df[per_topic_df["window"] == w]
        order = sub.groupby("model")[metric].mean().sort_values().index.tolist()
        m = len(order)
        idx_map = {name: i for i, name in enumerate(order)}
        grid = np.zeros((m, m), dtype=int)
        np.fill_diagonal(grid, diag_code)
        labels = [["" for _ in range(m)] for _ in range(m)]

        pw = pairwise_df[pairwise_df["window"] == w]
        for _, r in pw.iterrows():
            i, j = idx_map[r["model_a"]], idx_map[r["model_b"]]
            p = float(r[p_col])
            r_rb = float(r["rank_biserial"])  # > 0 means a better than b
            if include_p10:
                if p < 0.001:
                    lvl, star = 4, "***"
                elif p < 0.01:
                    lvl, star = 3, "**"
                elif p < 0.05:
                    lvl, star = 2, "*"
                elif p < 0.10:
                    lvl, star = 1, "†"
                else:
                    lvl, star = 0, ""
            else:
                if p < 0.001:
                    lvl, star = 3, "***"
                elif p < 0.01:
                    lvl, star = 2, "**"
                elif p < 0.05:
                    lvl, star = 1, "*"
                else:
                    lvl, star = 0, ""

            sgn = 1 if r_rb > 0 else (-1 if r_rb < 0 else 0)
            grid[i, j] = sgn * lvl
            grid[j, i] = -sgn * lvl
            labels[i][j] = star
            labels[j][i] = star

        ax.imshow(grid + offset, cmap=cmap, vmin=0, vmax=vmax, aspect="equal")
        for i in range(m):
            for j in range(m):
                if i == j:
                    ax.text(j, i, "—", ha="center", va="center", fontsize=7.5, color="#bbbbbb")
                elif labels[i][j]:
                    txt_color = "white" if abs(grid[i, j]) == offset else "#111111"
                    ax.text(j, i, labels[i][j], ha="center", va="center", fontsize=7.5, fontweight="bold", color=txt_color)

        ax.set_xticks(np.arange(m))
        ax.set_yticks(np.arange(m))
        ax.set_xticklabels(order, rotation=55, ha="right", fontsize=8.0)
        ax.set_yticklabels(order, fontsize=8.2)
        ax.set_xticks(np.arange(-0.5, m, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, m, 1), minor=True)
        ax.grid(which="minor", color="#cccccc", linestyle="-", linewidth=0.4)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.set_title(regime_titles.get(w, w), fontsize=11.0, fontweight="bold", pad=8)

    if include_p10:
        legend_handles = [
            Patch(facecolor="#1b7837", edgecolor="#444", label="Row better (p<0.001, ***)"),
            Patch(facecolor="#74c476", edgecolor="#444", label="Row better (p<0.01, **)"),
            Patch(facecolor="#bae4b3", edgecolor="#444", label="Row better (p<0.05, *)"),
            Patch(facecolor="#edf8e9", edgecolor="#444", label="Row better (p<0.10, †)"),
            Patch(facecolor="#f0f0f0", edgecolor="#444", label="ns"),
            Patch(facecolor="#fef0d9", edgecolor="#444", label="Row worse (p<0.10, †)"),
            Patch(facecolor="#fddbc7", edgecolor="#444", label="Row worse (p<0.05, *)"),
            Patch(facecolor="#ef8a62", edgecolor="#444", label="Row worse (p<0.01, **)"),
            Patch(facecolor="#b2182b", edgecolor="#444", label="Row worse (p<0.001, ***)"),
        ]
        leg_ncol = 5
    else:
        legend_handles = [
            Patch(facecolor="#1b7837", edgecolor="#444", label="Row better (p < 0.001, ***)"),
            Patch(facecolor="#7fbf7b", edgecolor="#444", label="Row better (p < 0.01, **)"),
            Patch(facecolor="#d9f0d3", edgecolor="#444", label="Row better (p < 0.05, *)"),
            Patch(facecolor="#f0f0f0", edgecolor="#444", label="Not significant (ns)"),
            Patch(facecolor="#fddbc7", edgecolor="#444", label="Row worse (p < 0.05, *)"),
            Patch(facecolor="#ef8a62", edgecolor="#444", label="Row worse (p < 0.01, **)"),
            Patch(facecolor="#b2182b", edgecolor="#444", label="Row worse (p < 0.001, ***)"),
        ]
        leg_ncol = 7
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.055 if include_p10 else 1.045),
        ncol=leg_ncol,
        frameon=False,
        fontsize=8.4,
    )
    corr_label = "Holm–Bonferroni adjusted" if use_holm else "Unadjusted"
    fig.suptitle(
        title or f"Pairwise Paired Wilcoxon Signed-Rank Test on Per-Topic {metric.upper()} ({corr_label}, Models Ordered Best → Worst)",
        fontsize=12.8,
        fontweight="bold",
        y=1.105 if include_p10 else 1.085,
    )
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_tier2_feature_group_comparison(
    summary_6col_df: pd.DataFrame,
    wilcoxon_by_group: dict[str, pd.DataFrame],
    save_path: Path,
    title: str | None = None,
) -> Path:
    """Plot a 3-panel grouped Mean MASE comparison across all 6 Tier 2 feature groups.

    Annotates bars with Holm-Bonferroni significance stars vs. Tier 1 (`Lagged Shares Only`):
    green = significantly better than Tier 1, red = significantly worse than Tier 1.
    """
    w_map: dict[tuple[str, str, str], tuple[str, str]] = {}
    for grp_lbl, dfw in wilcoxon_by_group.items():
        for _, r in dfw.iterrows():
            w_map[(str(r["window"]), str(r["model"]), grp_lbl)] = (str(r["sig_holm"]), str(r["direction"]))

    models = ["HuberRidge", "RandomForest", "TiDE", "TabPFN_v2"]
    model_labels = ["Huber-Ridge", "Random Forest", "TiDE", "TabPFN v2"]
    groups_all = [
        ("Lagged Shares Only (3)",          "Lagged Shares Only (3)",     "#5b6d82"),
        ("+ Primary Venues (7)",            "+ Primary Venues (7)",       "#f2a65a"),
        ("+ Synthesis & Maturity (6)",      "+ Synthesis & Maturity (6)", "#17becf"),
        ("+ 3-Yr Growth (4)",               "+ 3-Yr Growth (4)",          "#2ca02c"),
        ("+ Top-50 Inst. (4)",              "+ Top-50 Inst. (4)",         "#d64550"),
        ("+ All Publication Features (12)", "+ All Pub. Features (12)",   "#7b5ea7"),
    ]
    regime_specs = [
        ("emerging",    "Emerging (2008–2010, n=292)",    groups_all[:4], (1.20, 1.54)),
        ("established", "Established (2017–2019, n=292)", groups_all,     (1.80, 2.28)),
        ("full",        "Full (2023–2025, n=292)",        groups_all,     (2.35, 3.24)),
    ]

    fig, axes = plt.subplots(
        1, 3, figsize=(23.5, 6.5), constrained_layout=True, gridspec_kw={"width_ratios": [1.0, 1.46, 1.46]}
    )

    for ax, (w, rtitle, grps, ylim) in zip(axes, regime_specs):
        sub = summary_6col_df[summary_6col_df["window"] == w]
        naive_val = float(sub[sub["model"] == "Naive"]["mase_mean"].iloc[0])
        n_g = len(grps)
        x = np.arange(len(models)) * (1.26 if n_g == 6 else 1.14)
        width = 0.96 / n_g

        ax.axhline(naive_val, color="#222222", linestyle="--", linewidth=1.35, zorder=2)

        for gi, (g_key, g_short, col) in enumerate(grps):
            vals = []
            for m in models:
                row = sub[(sub["model"] == m) & (sub["feature_group"] == g_key)]
                vals.append(float(row["mase_mean"].iloc[0]) if len(row) else np.nan)
            offs = x + (gi - (n_g - 1) / 2.0) * width
            ax.bar(
                offs, vals, width=width * 0.88, color=col, edgecolor="#333333",
                linewidth=0.5, alpha=0.90, zorder=3, label=g_short if w == "established" else None,
            )

            for xi, m, val in zip(offs, models, vals):
                if np.isnan(val):
                    continue
                star, direction = w_map.get((w, m, g_key), ("ns", "Tie"))
                if star != "ns" and g_key != "Lagged Shares Only (3)":
                    lbl = f"{val:.3f}\n{star}"
                    tcol = "#1b7837" if direction == "Improved" else "#b2182b"
                    fw = "bold"
                else:
                    lbl = f"{val:.3f}"
                    tcol = "#222222"
                    fw = "normal"
                ax.text(
                    xi, val + (ylim[1] - ylim[0]) * 0.012, lbl,
                    ha="center", va="bottom", fontsize=6.0 if n_g == 6 else 6.6, fontweight=fw, color=tcol, zorder=5,
                )

        if w == "full":
            ax.text(
                x[0] - 0.56, naive_val - (ylim[1] - ylim[0]) * 0.015, f"Naive = {naive_val:.3f}",
                ha="left", va="top", fontsize=8.4, fontweight="bold", color="#222222",
                bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=1.2),
            )
        elif w == "established":
            ax.text(
                x[0] - 0.56, naive_val + (ylim[1] - ylim[0]) * 0.015, f"Naive = {naive_val:.3f}",
                ha="left", va="bottom", fontsize=8.4, fontweight="bold", color="#222222",
                bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=1.2),
            )
        else:
            ax.text(
                x[-1] + 0.52, ylim[1] - (ylim[1] - ylim[0]) * 0.08, f"--- Naive = {naive_val:.3f}",
                ha="right", va="top", fontsize=8.6, fontweight="bold", color="#222222",
                bbox=dict(facecolor="white", alpha=0.92, edgecolor="#cccccc", linewidth=0.6, pad=2.2),
            )

        ax.set_xticks(x)
        ax.set_xticklabels(model_labels, fontsize=9.8, fontweight="bold")
        ax.set_xlim(x[0] - 0.62, x[-1] + 0.62)
        ax.set_ylim(*ylim)
        ax.set_ylabel("Mean MASE (lower is better)", fontsize=9.8)
        ax.set_title(rtitle, fontsize=11.5, fontweight="bold", pad=8)
        ax.grid(axis="y", alpha=0.3, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=6, frameon=False, fontsize=9.3)
    fig.suptitle(
        title or (
            "Tier 2 Feature-Group Comparison — Mean MASE Across All 292 CS Topics\n"
            "(Stars vs. Lagged Shares Only via Paired Wilcoxon Signed-Rank Test, Holm–Bonferroni: "
            "† p<0.10, * p<0.05, ** p<0.01, *** p<0.001; green=better, red=worse)"
        ),
        fontsize=12.4, fontweight="bold", y=1.14,
    )
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_permutation_importance_dotplot(
    perm_df: pd.DataFrame,
    save_path: Path,
    windows: Iterable[str] = ("established", "full"),
    show_sd_bars: bool = True,
    title: str | None = None,
) -> Path:
    """Plot a 2-panel cross-model permutation importance dotplot with 4-model median bars and ±1 SD whiskers."""
    df_p = perm_df[~perm_df["feature"].str.startswith("y_lag")].copy()
    feat_group_tag = {
        "article_rel":         "[Venues]",
        "conference_rel":      "[Venues]",
        "preprint_rel":        "[Venues]",
        "other_rel":           "[Venues]",
        "review_per_research": "[Maturity]",
        "book_rel":            "[Maturity]",
        "dissertation_rel":    "[Maturity]",
        "growth3_soft":        "[Growth]",
        "bigplayer_rel":       "[Top-50]",
    }
    model_styles = {
        "HuberRidge":   ("Huber-Ridge",   "#fd8d3c", "D", 6.2),
        "RandomForest": ("Random Forest", "#41ab5d", "s", 6.2),
        "TiDE":         ("TiDE",          "#d62728", "o", 6.5),
        "TabPFN_v2":    ("TabPFN v2",     "#9467bd", "^", 6.8),
    }
    regime_titles = {
        "emerging": "Emerging (2008–2010, n=292)",
        "established": "Established (2017–2019, n=292)",
        "full": "Full (2023–2025, n=292)",
    }
    has_std = show_sd_bars and ("perm_mase_std" in df_p.columns)
    use_windows = list(windows)
    fig, axes = plt.subplots(1, len(use_windows), figsize=(8.6 * len(use_windows), 6.5), constrained_layout=True)
    axes = np.atleast_1d(axes)

    for idx_w, (ax, w) in enumerate(zip(axes, use_windows)):
        sub = df_p[df_p["window"] == w]
        piv = sub.pivot(index="feature", columns="model", values="perm_mase_mean")
        piv_sd = sub.pivot(index="feature", columns="model", values="perm_mase_std") if has_std else None
        order = piv.median(axis=1).sort_values(ascending=True).index.tolist()
        piv = piv.reindex(order)
        if piv_sd is not None:
            piv_sd = piv_sd.reindex(order)
        y_pos = np.arange(len(order))

        med_vals = piv.median(axis=1).to_numpy()
        bar_cols = ["#b8e0b8" if v > 0 else "#f4b8b8" for v in med_vals]
        ax.barh(
            y_pos, med_vals, height=0.58, color=bar_cols, alpha=0.58,
            edgecolor="#555555", linewidth=0.6, zorder=2,
            label="4-Model Median" if idx_w == 0 else None,
        )
        ax.axvline(0.0, color="#222222", linestyle="--", linewidth=1.25, zorder=1)

        present_models = [m for m in model_styles if m in piv.columns]
        n_m = len(present_models)
        y_offsets = np.linspace(-0.18, 0.18, n_m) if n_m > 1 else np.array([0.0])

        for m_key, y_off in zip(present_models, y_offsets):
            m_lbl, col, mk, msz = model_styles[m_key]
            x_vals = piv[m_key].to_numpy(dtype=float)
            x_errs = piv_sd[m_key].to_numpy(dtype=float) if piv_sd is not None else None
            ax.errorbar(
                x_vals, y_pos + y_off, xerr=x_errs, fmt=mk,
                color=col, ecolor=col, elinewidth=1.15, capsize=2.2, capthick=1.0,
                markersize=msz, markeredgecolor="#222222", markeredgewidth=0.65,
                alpha=0.92, zorder=4, label=m_lbl if idx_w == 0 else None,
            )

        xmin, xmax = ax.get_xlim()
        span = xmax - xmin
        ax.set_xlim(xmin - span * 0.04, xmax + span * 0.16)
        for yi, feat_name in enumerate(order):
            k_pos = int((piv.loc[feat_name, present_models] > 0).sum())
            tcol = "#1b7837" if k_pos == n_m else ("#b2182b" if k_pos <= 1 else "#444444")
            ax.text(xmax + span * 0.03, yi, f"{k_pos}/{n_m} +", va="center", ha="left", fontsize=9.0, fontweight="bold", color=tcol)

        ax.set_yticks(y_pos)
        ax.set_yticklabels([f"{f}  {feat_group_tag.get(f, '')}" for f in order], fontsize=9.6)
        ax.set_xlabel("Permutation Δ Mean MASE (+ = useful signal, − = hurts forecast)", fontsize=9.6)
        ax.set_title(regime_titles.get(w, w), fontsize=11.5, fontweight="bold", pad=8)
        ax.grid(axis="x", alpha=0.3, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=len(labels), frameon=False, fontsize=9.5)
    sd_note = " ± 1 SD across repeats" if has_std else ""
    fig.suptitle(
        title or (
            "4-Model Permutation Importance — Publication Features Tagged by Group (`pub_all`, 9 Covariates)\n"
            f"(Bars = 4-Model Median; Markers = Individual Models{sd_note}; Right Labels = Models with Positive Signal)"
        ),
        fontsize=12.2, fontweight="bold", y=1.13,
    )
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_permutation_importance_heatmap(
    perm_df: pd.DataFrame,
    save_path: Path,
    windows: Iterable[str] = ("established", "full"),
    title: str | None = None,
) -> Path:
    """Plot a 2-panel cross-model permutation importance heatmap on publication covariates."""
    df_p = perm_df[~perm_df["feature"].str.startswith("y_lag")].copy()
    model_order = [m for m in ("HuberRidge", "RandomForest", "TiDE", "TabPFN_v2") if m in set(df_p["model"])]
    regime_titles = {
        "emerging": "Emerging (2008–2010, n=292)",
        "established": "Established (2017–2019, n=292)",
        "full": "Full (2023–2025, n=292)",
    }
    use_windows = list(windows)
    fig, axes = plt.subplots(1, len(use_windows), figsize=(7.75 * len(use_windows), 6.0), constrained_layout=True)
    axes = np.atleast_1d(axes)

    for ax, w in zip(axes, use_windows):
        sub = df_p[df_p["window"] == w]
        piv = sub.pivot(index="feature", columns="model", values="perm_mase_mean").reindex(columns=model_order)
        order_f = piv.mean(axis=1).sort_values(ascending=False).index.tolist()
        piv = piv.reindex(order_f)
        mat = piv.to_numpy(dtype=float)
        vmax = max(0.10, float(np.percentile(np.abs(mat), 98)))
        im = ax.imshow(mat, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat[i, j]
                txt_col = "white" if abs(v) > vmax * 0.62 else "#111111"
                ax.text(j, i, f"{v:+.3f}", ha="center", va="center", fontsize=9.2, fontweight="bold", color=txt_col)
        ax.set_xticks(np.arange(len(model_order)))
        ax.set_xticklabels(model_order, fontsize=9.8, fontweight="bold")
        ax.set_yticks(np.arange(len(order_f)))
        ax.set_yticklabels(order_f, fontsize=9.5)
        ax.set_title(regime_titles.get(w, w), fontsize=11.5, fontweight="bold", pad=8)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Permutation Δ Mean MASE (+ = helps, − = hurts)", fontsize=8.8)

    fig.suptitle(
        title or (
            "Cross-Model Permutation Importance — All Publication Features (`pub_all`, 12 feats)\n"
            "Green (> 0): shuffling worsens MASE (useful signal)  |  Red (< 0): shuffling improves MASE (hurts forecast)"
        ),
        fontsize=12.4, fontweight="bold",
    )
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_tier3_residual_comparison(
    summary_df: pd.DataFrame,
    wilcoxon_vs_base: pd.DataFrame,
    naive_mase: float,
    save_path: Path,
    base_tiers: Iterable[str] = ("ts_only", "pub_mix", "pub_growth3"),
    title: str | None = None,
) -> Path:
    """Plot grouped `full` (2023–2025) Mean MASE comparing Base vs. 2-Stage Residual models.

    Annotates bars with Holm-Bonferroni significance stars vs. each panel's Stage-1 base tier.
    """
    tier_titles = {
        "ts_only": "Base: Tier 1 (`ts_only`)",
        "pub_mix": "Base: Tier 2 (`pub_mix`)",
        "pub_growth3": "Base: Tier 2 (`pub_growth3`)",
    }
    models = ["HuberRidge", "RandomForest", "TiDE", "TabPFN_v2"]
    model_labels = ["Huber-Ridge", "Random Forest", "TiDE", "TabPFN v2"]

    w_map: dict[tuple[str, str, str], tuple[str, str]] = {}
    if wilcoxon_vs_base is not None and len(wilcoxon_vs_base):
        for _, r in wilcoxon_vs_base.iterrows():
            w_map[(str(r["base_tier"]), str(r["variant"]), str(r["model"]))] = (
                str(r["sig_holm"]),
                str(r["direction"]),
            )

    variant_palette = {
        "Base (Stage 1)":            "#5b6d82",
        "+ Companies: Levels (3)":   "#2ca02c",
        "+ Companies: All (4)":      "#1f77b4",
        "+ Pub Control: Growth3":    "#f2a65a",
        "+ Pub Control: Mix (7)":    "#9467bd",
    }

    use_bases = [b for b in base_tiers if b in set(summary_df["base_tier"])]
    bar_counts = [
        max(1, len([v for v in variant_palette if v in set(summary_df[summary_df["base_tier"] == bt]["variant"])]))
        for bt in use_bases
    ]
    width_ratios = [max(1.0, c / 3.0) for c in bar_counts]
    fig, axes = plt.subplots(
        1, len(use_bases),
        figsize=(21.5, 6.0) if len(use_bases) == 3 else (7.5 * len(use_bases), 6.0),
        constrained_layout=True,
        gridspec_kw={"width_ratios": width_ratios},
    )
    axes = np.atleast_1d(axes)

    for idx_b, (ax, bt) in enumerate(zip(axes, use_bases)):
        sub = summary_df[summary_df["base_tier"] == bt]
        present_vars = [v for v in variant_palette if v in set(sub["variant"])]
        n_v = len(present_vars)
        x = np.arange(len(models)) * (1.22 if n_v >= 5 else 1.12)
        width = 0.92 / max(n_v, 1)

        vals_all = sub[sub["model"].isin(models)]["mase_mean"].to_numpy(dtype=float)
        ymin = max(2.20, float(np.nanmin(np.append(vals_all, naive_mase))) - 0.14)
        ymax = float(np.nanmax(np.append(vals_all, naive_mase))) + 0.16

        ax.axhline(naive_mase, color="#222222", linestyle="--", linewidth=1.35, zorder=2)

        for vi, var_lbl in enumerate(present_vars):
            col = variant_palette[var_lbl]
            vals = []
            for m in models:
                r = sub[(sub["model"] == m) & (sub["variant"] == var_lbl)]
                vals.append(float(r["mase_mean"].iloc[0]) if len(r) else np.nan)
            offs = x + (vi - (n_v - 1) / 2.0) * width
            ax.bar(
                offs, vals, width=width * 0.88, color=col, edgecolor="#333333",
                linewidth=0.55, alpha=0.90, zorder=3,
                label=var_lbl if idx_b == 0 else None,
            )
            for xi, m, val in zip(offs, models, vals):
                if np.isnan(val):
                    continue
                star, direction = w_map.get((bt, var_lbl, m), ("ns", "Tie"))
                if star != "ns" and var_lbl != "Base (Stage 1)":
                    lbl = f"{val:.3f}\n{star}"
                    tcol = "#1b7837" if direction == "Improved" else "#b2182b"
                    fw = "bold"
                else:
                    lbl = f"{val:.3f}"
                    tcol = "#222222"
                    fw = "normal"
                ax.text(
                    xi, val + (ymax - ymin) * 0.015, lbl,
                    ha="center", va="bottom", fontsize=6.4 if n_v >= 5 else 7.2, fontweight=fw, color=tcol, zorder=5,
                )

        ax.text(
            x[0] - 0.48, naive_mase - (ymax - ymin) * 0.02, f"Naive = {naive_mase:.3f}",
            ha="left", va="top", fontsize=8.3, fontweight="bold", color="#222222",
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1.2),
        )
        ax.set_xticks(x)
        ax.set_xticklabels(model_labels, fontsize=9.6, fontweight="bold")
        ax.set_xlim(x[0] - 0.56, x[-1] + 0.56)
        ax.set_ylim(ymin, ymax)
        ax.set_ylabel("Mean MASE (lower is better)", fontsize=9.8)
        ax.set_title(tier_titles.get(bt, bt), fontsize=11.3, fontweight="bold", pad=8)
        ax.grid(axis="y", alpha=0.3, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Collect legend entries across all axes so variants present only on panel 0 still appear
    seen_lbls: dict[str, object] = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen_lbls.setdefault(l, h)
    fig.legend(
        list(seen_lbls.values()), list(seen_lbls.keys()),
        loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=min(len(seen_lbls), 5),
        frameon=False, fontsize=9.4,
    )
    fig.suptitle(
        title or (
            "Tier 3 (2-Stage Huber-Ridge Residual Correction) — Full Regime (2023–2025, All 292 CS Topics)\n"
            "(Stars vs. Stage-1 Base via Paired Wilcoxon Signed-Rank Test, Holm–Bonferroni: "
            "† p<0.10, * p<0.05, ** p<0.01, *** p<0.001; green=better, red=worse)"
        ),
        fontsize=12.2, fontweight="bold", y=1.14,
    )
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_tier3_horizon_and_coefs(
    horizon_df: pd.DataFrame,
    coef_df: pd.DataFrame,
    save_path: Path,
    base_tier: str = "ts_only",
    title: str | None = None,
) -> Path:
    """Plot per-horizon (h=1,2,3) Mean MASE delta and Stage-2 standardized Huber-Ridge coefficients."""
    models = ["HuberRidge", "RandomForest", "TiDE", "TabPFN_v2"]
    model_labels = {
        "HuberRidge": "Huber-Ridge",
        "RandomForest": "Random Forest",
        "TiDE": "TiDE",
        "TabPFN_v2": "TabPFN v2",
    }
    model_colors = {
        "HuberRidge": "#fd8d3c",
        "RandomForest": "#41ab5d",
        "TiDE": "#d62728",
        "TabPFN_v2": "#9467bd",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.6), constrained_layout=True)

    # Left panel: Δ Mean MASE (Tier 3 - Base) by forecast horizon h=1 (2023), h=2 (2024), h=3 (2025)
    sub_h = horizon_df[horizon_df["base_tier"] == base_tier]
    h_vals = [1, 2, 3]
    x = np.arange(len(h_vals))
    w = 0.18
    ax1.axhline(0.0, color="#222222", linestyle="--", linewidth=1.2, zorder=1)
    for mi, m in enumerate(models):
        sm = sub_h[sub_h["model"] == m].set_index("h")
        deltas = [float(sm.loc[h, "delta_mase"]) if h in sm.index else np.nan for h in h_vals]
        offs = x + (mi - 1.5) * w
        ax1.bar(
            offs, deltas, width=w * 0.9, color=model_colors[m], edgecolor="#333333",
            linewidth=0.55, alpha=0.90, label=model_labels[m], zorder=3,
        )
        for xi, dv in zip(offs, deltas):
            if np.isnan(dv):
                continue
            va = "bottom" if dv >= 0 else "top"
            pad = 0.002 if dv >= 0 else -0.002
            ax1.text(xi, dv + pad, f"{dv:+.3f}", ha="center", va=va, fontsize=7.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["h=1 (2023)", "h=2 (2024)", "h=3 (2025)"], fontsize=10.0, fontweight="bold")
    ax1.set_ylabel("Δ Mean MASE (Tier 3 − Base; negative = improved)", fontsize=9.6)
    ax1.set_title("Per-Horizon Impact (`comp_levels`, 3 feats)", fontsize=11.3, fontweight="bold", pad=8)
    ax1.grid(axis="y", alpha=0.3, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, fontsize=9.0, loc="best")

    # Right panel: Stage-2 standardized Huber-Ridge coefficients across the 4 Stage-1 backbones
    sub_c = coef_df[coef_df["base_tier"] == base_tier]
    feats = [f for f in COMP_ALL_COLS if f in set(sub_c["feature"])]
    y = np.arange(len(feats))
    bh = 0.18
    ax2.axvline(0.0, color="#222222", linestyle="--", linewidth=1.2, zorder=1)
    for mi, m in enumerate(models):
        sm = sub_c[sub_c["model"] == m].set_index("feature")
        cvals = [float(sm.loc[f, "coef"]) if f in sm.index else np.nan for f in feats]
        offs = y + (mi - 1.5) * bh
        ax2.barh(
            offs, cvals, height=bh * 0.9, color=model_colors[m], edgecolor="#333333",
            linewidth=0.55, alpha=0.90, label=model_labels[m], zorder=3,
        )
    ax2.set_yticks(y)
    ax2.set_yticklabels(feats, fontsize=10.0)
    ax2.set_xlabel("Standardized Huber-Ridge Coef (MASE-units / yr per 1 SD)", fontsize=9.5)
    ax2.set_title("Stage-2 Residual Weights (`fit_intercept=False`)", fontsize=11.3, fontweight="bold", pad=8)
    ax2.grid(axis="x", alpha=0.3, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        title or f"Tier 3 Diagnostics on Base `{base_tier}` — Per-Horizon Effect & Stage-2 Company Weights",
        fontsize=12.4, fontweight="bold", y=1.04,
    )
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_tier3_method_comparison(
    comp_df: pd.DataFrame,
    wilcoxon_df: pd.DataFrame,
    naive_mase: float,
    save_path: Path,
    method_order: Sequence[str] | None = None,
    title: str | None = None,
) -> Path:
    """Plot a single-panel head-to-head comparison of Tier 3 modeling strategies on `ts_only` (`full`).

    Compares Base Tier 1 (`ts_only`), 2-Stage Linear (Huber-Ridge), 2-Stage Nonlinear (Shallow RF, TabPFN),
    and Direct Full-Sequence Joint Training with `company_data_available` indicator.
    """
    models = ["HuberRidge", "RandomForest", "TiDE", "TabPFN_v2"]
    model_labels = ["Huber-Ridge", "Random Forest", "TiDE", "TabPFN v2"]
    palette = {
        "Base: Tier 1 (ts_only)":             "#5b6d82",
        "2-Stage Ridge (Levels 3)":           "#2ca02c",
        "2-Stage Shallow RF (Levels 3)":      "#17becf",
        "2-Stage TabPFN v2 (Levels 3)":       "#9467bd",
        "Direct Full-Seq + Flag (Levels 3)":  "#fd8d3c",
        "Direct Full-Seq + Flag (All 4)":     "#d64550",
    }
    methods = list(method_order) if method_order is not None else [m for m in palette if m in set(comp_df["method"])]
    w_map = {}
    if wilcoxon_df is not None and len(wilcoxon_df):
        for _, r in wilcoxon_df.iterrows():
            w_map[(str(r["method"]), str(r["model"]))] = (str(r["sig_holm"]), str(r["direction"]))

    fig, ax = plt.subplots(figsize=(15.5, 6.0), constrained_layout=True)
    n_m = len(methods)
    x = np.arange(len(models)) * 1.25
    width = 0.96 / max(n_m, 1)

    vals_all = comp_df[comp_df["model"].isin(models)]["mase_mean"].to_numpy(dtype=float)
    ymin = max(2.25, float(np.nanmin(np.append(vals_all, naive_mase))) - 0.12)
    ymax = float(np.nanmax(np.append(vals_all, naive_mase))) + 0.16

    ax.axhline(naive_mase, color="#222222", linestyle="--", linewidth=1.35, zorder=2)

    for mi, m_lbl in enumerate(methods):
        col = palette.get(m_lbl, "#888888")
        vals = []
        for m in models:
            r = comp_df[(comp_df["model"] == m) & (comp_df["method"] == m_lbl)]
            vals.append(float(r["mase_mean"].iloc[0]) if len(r) else np.nan)
        offs = x + (mi - (n_m - 1) / 2.0) * width
        ax.bar(
            offs, vals, width=width * 0.88, color=col, edgecolor="#333333",
            linewidth=0.55, alpha=0.90, zorder=3, label=m_lbl,
        )
        for xi, m, val in zip(offs, models, vals):
            if np.isnan(val):
                continue
            star, direction = w_map.get((m_lbl, m), ("ns", "Tie"))
            if star != "ns" and m_lbl != "Base: Tier 1 (ts_only)":
                lbl = f"{val:.3f}\n{star}"
                tcol = "#1b7837" if direction == "Improved" else "#b2182b"
                fw = "bold"
            else:
                lbl = f"{val:.3f}"
                tcol = "#222222"
                fw = "normal"
            ax.text(
                xi, val + (ymax - ymin) * 0.015, lbl,
                ha="center", va="bottom", fontsize=7.0, fontweight=fw, color=tcol, zorder=5,
            )

    ax.text(
        x[0] - 0.56, naive_mase - (ymax - ymin) * 0.018, f"Naive = {naive_mase:.3f}",
        ha="left", va="top", fontsize=8.8, fontweight="bold", color="#222222",
        bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=1.4),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(model_labels, fontsize=10.5, fontweight="bold")
    ax.set_xlim(x[0] - 0.62, x[-1] + 0.62)
    ax.set_ylim(ymin, ymax)
    ax.set_ylabel("Mean MASE (lower is better)", fontsize=10.2)
    ax.grid(axis="y", alpha=0.3, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=3, frameon=False, fontsize=9.4)
    fig.suptitle(
        title or (
            "Tier 3 Strategy Comparison on `ts_only` Base — Full Regime (2023–2025, All 292 CS Topics)\n"
            "(2-Stage Linear vs. 2-Stage Nonlinear vs. Direct Full-Sequence + Indicator Flag; Stars vs. Tier 1 `ts_only`)"
        ),
        fontsize=12.2, fontweight="bold", y=1.10,
    )
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return save_path

