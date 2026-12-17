"""Level-1 autoregressive lag-window temporal CV sweep (L in {1, 2, 3, 4, 5}).

Reproduces the lag-length cross-validation table reported in Appendix G (Table VII):
- Emerging (train 2000-2007): L >= 4 drops h=2 in Fold 1; CV selects L=2.
- Established (2000-2016) & Full (2000-2022): all four models select L=5.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import src.ml_models as mm
import src.ml_pipeline as mp


def main() -> None:
    """Run the lag-length sweep for every regime and model and save the validation table."""
    rows = []
    for L in [1, 2, 3, 4, 5]:
        windows = ("emerging", "established", "full") if L <= 4 else ("established", "full")
        panel, lag_cols = mp.build_base_share_panel(n_lags=L)
        test_scales = mp.compute_test_origin_scales(panel)
        cv_folds = mp.build_temporal_cv_folds(panel, lag_cols, windows=windows)

        print(f"\n================ L = {L} ({lag_cols}) ================")
        for w in windows:
            f0 = cv_folds[w][0]
            h_counts = {h: len(f0[h]["y_tr"]) // 292 for h in sorted(f0)}
            print(f"  {w:11s} fold1 train origin-years per h: {h_counts}")

        # 1. Huber-Ridge
        h_cv, h_bp = mm.tune_huber_ridge(cv_folds, feature_set=f"ts_L{L}")
        _, _, h_sum, _ = mp.refit_and_evaluate_direct(
            panel, lag_cols, "HuberRidge", mm.fit_predict_huber, h_bp,
            feature_set=f"ts_L{L}", test_scales=test_scales, windows=windows,
        )
        for w in windows:
            val_m = float(h_cv[h_cv["window"] == w]["val_mase_mean"].min())
            test_m = float(h_sum[h_sum["window"] == w]["mase_mean"].iloc[0])
            rows.append({"L": L, "window": w, "model": "HuberRidge", "val_mase": val_m, "test_mase": test_m})

        # 2. Random Forest
        mf_grid = tuple(sorted(set(range(1, min(L, 4) + 1)) | {L}))
        r_cv, r_bp = mm.tune_random_forest(cv_folds, max_feat_grid=mf_grid, feature_set=f"ts_L{L}")
        _, _, r_sum, _ = mp.refit_and_evaluate_direct(
            panel, lag_cols, "RandomForest", mm.fit_predict_rf, r_bp,
            feature_set=f"ts_L{L}", test_scales=test_scales, windows=windows,
        )
        for w in windows:
            val_m = float(r_cv[r_cv["window"] == w]["val_mase_mean"].min())
            test_m = float(r_sum[r_sum["window"] == w]["mase_mean"].iloc[0])
            rows.append({"L": L, "window": w, "model": "RandomForest", "val_mase": val_m, "test_mase": test_m})

        # 3. TabPFN v2
        t_cv, t_bp = mm.evaluate_tabpfn_cv(cv_folds, feature_set=f"ts_L{L}")
        _, _, t_sum, _ = mp.refit_and_evaluate_direct(
            panel, lag_cols, "TabPFN_v2", mm.fit_predict_tabpfn, t_bp,
            feature_set=f"ts_L{L}", test_scales=test_scales, windows=windows,
        )
        for w in windows:
            val_m = float(t_cv[t_cv["window"] == w]["val_mase_mean"].min())
            test_m = float(t_sum[t_sum["window"] == w]["mase_mean"].iloc[0])
            rows.append({"L": L, "window": w, "model": "TabPFN_v2", "val_mase": val_m, "test_mase": test_m})

        # 4. TiDE
        ti_cv, ti_bp, _, _, ti_sum = mm.tune_and_evaluate_tide(
            panel, lag_cols, feature_set=f"ts_L{L}", test_scales=test_scales, windows=windows,
        )
        for w in windows:
            val_m = float(ti_cv[ti_cv["window"] == w]["val_mase_mean"].min())
            test_m = float(ti_sum[ti_sum["window"] == w]["mase_mean"].iloc[0])
            rows.append({"L": L, "window": w, "model": "TiDE", "val_mase": val_m, "test_mase": test_m})

        cur = pd.DataFrame([r for r in rows if r["L"] == L])
        print(cur.to_string(index=False))

    out_dir = REPO / "results" / "ml_share" / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "lag_sensitivity_results.csv"
    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_csv, index=False)
    print(f"\nSaved: {out_csv}")
    print("\n================ FINAL SUMMARY (VAL MASE) ================")
    print(out_df.pivot_table(index=["window", "model"], columns="L", values="val_mase").round(4).to_string())
    print("\n================ FINAL SUMMARY (TEST MASE) ================")
    print(out_df.pivot_table(index=["window", "model"], columns="L", values="test_mase").round(4).to_string())


if __name__ == "__main__":
    main()
