"""Level-2 publication m-estimate shrinkage sensitivity sweep (m in {0, 30, 100}).

Evaluates all m-dependent publication feature groups across the CV-selected
per-regime lag windows (L=2 in Emerging, L=5 in Established and Full), verifying
that temporal-CV validation Mean MASE is virtually invariant to m (default m=30).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import src.ml_models as mm
import src.ml_pipeline as mp


def main() -> None:
    """Run the m-shrinkage sweep over publication feature groups and save the validation table."""
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    base_panel, _ = mp.build_base_share_panel()
    test_scales = mp.compute_test_origin_scales(base_panel)

    groups = [
        ("pub_venues", mp.PUB_VENUES_COLS, ("emerging", "established", "full")),
        ("pub_maturity", mp.PUB_MATURITY_COLS, ("emerging", "established", "full")),
        ("pub_bigplayer", ["bigplayer_rel"], ("established", "full")),
        ("pub_all", mp.PUB_ALL_COLS, ("established", "full")),
    ]

    rows = []
    for m_val in [0, 30, 100]:
        for gname, pcols, wins in groups:
            g_t0 = time.time()
            panel, added = mp.attach_publication_features(base_panel, pub_cols=pcols, m=m_val)
            fcols = mp.get_regime_feature_cols(added, regime_n_lags=mp.REGIME_N_LAGS)
            cv_folds = mp.build_temporal_cv_folds(panel, fcols, windows=wins)

            # 1. Huber-Ridge
            h_cv, h_bp = mm.tune_huber_ridge(cv_folds, max_iter=1000, feature_set=f"{gname}_m{m_val}")
            _, _, h_sum, _ = mp.refit_and_evaluate_direct(
                panel, fcols, "HuberRidge", mm.fit_predict_huber, h_bp,
                feature_set=f"{gname}_m{m_val}", test_scales=test_scales, windows=wins,
            )
            for w in wins:
                rows.append({
                    "m": m_val, "group": gname, "window": w, "model": "HuberRidge",
                    "val_mase": float(h_cv[h_cv["window"] == w]["val_mase_mean"].min()),
                    "test_mase": float(h_sum[h_sum["window"] == w]["mase_mean"].iloc[0]),
                })

            # 2. Random Forest
            r_cv, r_bp = mm.tune_random_forest(cv_folds, max_feat_grid=None, feature_set=f"{gname}_m{m_val}")
            _, _, r_sum, _ = mp.refit_and_evaluate_direct(
                panel, fcols, "RandomForest", mm.fit_predict_rf, r_bp,
                feature_set=f"{gname}_m{m_val}", test_scales=test_scales, windows=wins,
            )
            for w in wins:
                rows.append({
                    "m": m_val, "group": gname, "window": w, "model": "RandomForest",
                    "val_mase": float(r_cv[r_cv["window"] == w]["val_mase_mean"].min()),
                    "test_mase": float(r_sum[r_sum["window"] == w]["mase_mean"].iloc[0]),
                })

            # 3. TabPFN v2
            p_cv, p_bp = mm.evaluate_tabpfn_cv(cv_folds, device=dev, feature_set=f"{gname}_m{m_val}")
            _, _, p_sum, _ = mp.refit_and_evaluate_direct(
                panel, fcols, "TabPFN_v2", mm.fit_predict_tabpfn, p_bp,
                feature_set=f"{gname}_m{m_val}", test_scales=test_scales, windows=wins,
            )
            for w in wins:
                rows.append({
                    "m": m_val, "group": gname, "window": w, "model": "TabPFN_v2",
                    "val_mase": float(p_cv[p_cv["window"] == w]["val_mase_mean"].min()),
                    "test_mase": float(p_sum[p_sum["window"] == w]["mase_mean"].iloc[0]),
                })

            # 4. TiDE on pub_all (all 8 m-dependent features jointly)
            if gname == "pub_all":
                ti_cv, _, _, _, ti_sum = mm.tune_and_evaluate_tide(
                    panel, fcols, feature_set=f"{gname}_m{m_val}", test_scales=test_scales, windows=wins,
                )
                for w in wins:
                    rows.append({
                        "m": m_val, "group": gname, "window": w, "model": "TiDE",
                        "val_mase": float(ti_cv[ti_cv["window"] == w]["val_mase_mean"].min()),
                        "test_mase": float(ti_sum[ti_sum["window"] == w]["mase_mean"].iloc[0]),
                    })

            print(f"Done m={m_val:3d} | {gname:14s} in {time.time() - g_t0:5.1f}s", flush=True)

    out_dir = REPO / "results" / "ml_share" / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "m_sensitivity_results.csv"
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"\nSaved: {out_csv}", flush=True)

    print("\n================ VALIDATION MEAN MASE (CV — STRICTLY CAUSAL) ================", flush=True)
    piv_v = df.pivot_table(index=["group", "window", "model"], columns="m", values="val_mase")
    piv_v["best_m"] = piv_v.idxmin(axis=1)
    piv_v["spread"] = piv_v[[0, 30, 100]].max(axis=1) - piv_v[[0, 30, 100]].min(axis=1)
    print(piv_v.round(4).to_string(), flush=True)
    print("\nCV best_m counts:", piv_v["best_m"].value_counts().to_dict(), flush=True)
    print("Mean CV MASE across all (group, window, model):", piv_v[[0, 30, 100]].mean().round(4).to_dict(), flush=True)

    print("\n================ TEST MEAN MASE ================", flush=True)
    piv_t = df.pivot_table(index=["group", "window", "model"], columns="m", values="test_mase")
    piv_t["best_m"] = piv_t.idxmin(axis=1)
    piv_t["spread"] = piv_t[[0, 30, 100]].max(axis=1) - piv_t[[0, 30, 100]].min(axis=1)
    print(piv_t.round(4).to_string(), flush=True)
    print("\nTest best_m counts:", piv_t["best_m"].value_counts().to_dict(), flush=True)
    print("Mean Test MASE across all (group, window, model):", piv_t[[0, 30, 100]].mean().round(4).to_dict(), flush=True)
    print(f"\nFinished m-sensitivity sweep in {(time.time() - t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
