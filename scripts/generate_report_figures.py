"""Generate all 300-DPI IEEE report figures from saved Level 1-3 outputs.

Produces:
- results/ml_share/tier23_compact_heatmap.png      (Main Fig. 1: Levels 2 & 3 ΔMASE heatmap)
- results/ml_share/tier3/tier3_horizon_delta.png   (Appendix Fig.: Level-3 per-horizon ΔMASE)
- results/ml_share/tier3/tier3_method_comparison.png (Appendix Fig.: Level-3 strategy ablation)
- results/ml_share/ts_only/tide_convergence_check.png (Appendix Fig.: TiDE convergence curves)

Run `python scripts/generate_report_figures.py` from the repository root (pass `--skip-tide`
to regenerate only the CSV-based figures without retraining TiDE convergence curves).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.ml_models import _build_tide_module
from src.ml_pipeline import (
    CV_FOLD_SPECS,
    HORIZON,
    N_LAGS,
    REGIME_N_LAGS,
    WINDOWS,
    build_base_share_panel,
    compute_causal_topic_scales,
    val_topic_metrics,
)

MODELS = ["HuberRidge", "RandomForest", "TiDE", "TabPFN_v2"]
MODEL_LABELS = ["Huber-Ridge", "Random Forest", "TiDE", "TabPFN v2"]
MODEL_COLORS = ["#f28e2b", "#3aa655", "#d62728", "#8c6bb1"]


def plot_tier23_compact_heatmap(res_root: Path) -> Path:
    """Main Fig. 1: Single-column 4x7 ΔMASE heatmap (Levels 2 & 3 headline signals)."""
    t2 = pd.read_csv(res_root / "tier2_6col_summary.csv")
    t3 = pd.read_csv(res_root / "tier3" / "tier3_vs_base_comparison.csv")

    base_map = {
        (r["window"], r["model"]): float(r["mase_mean"])
        for _, r in t2[t2["feature_set"] == "ts_only"].iterrows()
    }
    t2_delta = {
        (r["window"], r["feature_set"], r["model"]): float(r["mase_mean"]) - base_map[(r["window"], r["model"])]
        for _, r in t2.iterrows()
        if r["model"] in MODELS and r["feature_set"] != "ts_only"
    }

    t3_sub = t3[t3["base_tier"] == "ts_only"]
    t3_comp = {
        r["model"]: float(r["mean_diff"])
        for _, r in t3_sub[t3_sub["variant"] == "+ Companies: Levels (3)"].iterrows()
    }
    t3_pub = {
        r["model"]: float(r["mean_diff"])
        for _, r in t3_sub[t3_sub["variant"] == "+ Pub Control: Growth3"].iterrows()
    }

    mat = np.zeros((4, 7), dtype=float)
    for i, m in enumerate(MODELS):
        mat[i, 0] = t2_delta[("emerging", "pub_growth3", m)]
        mat[i, 1] = t2_delta[("established", "pub_growth3", m)]
        mat[i, 2] = t2_delta[("full", "pub_growth3", m)]
        mat[i, 3] = t2_delta[("full", "pub_maturity", m)]
        mat[i, 4] = t2_delta[("full", "pub_all", m)]
        mat[i, 5] = t3_comp[m]
        mat[i, 6] = t3_pub[m]

    col_labels = [
        "Emg.\n3-Yr Gr.",
        "Est.\n3-Yr Gr.",
        "Full\n3-Yr Gr.",
        "Full\nSynth.",
        "Full\nAll Pub.",
        "Comp.\n(3)",
        "Pub Ctrl\n(Gr.3)",
    ]
    group_spans = [
        ("Level 2: Publications", 0, 4),
        ("Level 3 (Full)", 5, 6),
    ]

    plt.rcParams.update({"font.family": "sans-serif"})
    fig, ax = plt.subplots(figsize=(4.95, 2.12))
    cmap = plt.get_cmap("RdYlGn_r").copy()
    norm = mcolors.TwoSlopeNorm(vmin=-0.06, vcenter=0.0, vmax=0.25)
    im = ax.imshow(mat, cmap=cmap, norm=norm, aspect="auto")

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt = "0.00" if abs(val) < 0.005 else f"{val:+.2f}"
            color = "white" if (val >= 0.175 or val <= -0.055) else "#111111"
            weight = "bold" if val <= -0.0095 else "normal"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7.4, color=color, fontweight=weight)

    ax.set_xticks(np.arange(7))
    ax.set_xticklabels(col_labels, fontsize=6.9)
    ax.set_yticks(np.arange(4))
    ax.set_yticklabels(MODEL_LABELS, fontsize=7.2, fontweight="bold")
    ax.tick_params(length=0, pad=3)

    ax.set_xticks(np.arange(-0.5, 7, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 4, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.axvline(4.5, color="#222222", linewidth=1.6)

    for title, c0, c1 in group_spans:
        ax.text(0.5 * (c0 + c1), -0.68, title, ha="center", va="bottom", fontsize=7.6, fontweight="bold", clip_on=False)
        ax.plot([c0 - 0.38, c1 + 0.38], [-0.57, -0.57], color="#444444", linewidth=0.9, clip_on=False)

    for sp in ax.spines.values():
        sp.set_visible(False)

    cbar = plt.colorbar(im, ax=ax, fraction=0.032, pad=0.025, aspect=14)
    cbar.set_ticks([-0.05, 0.0, 0.10, 0.20])
    cbar.set_ticklabels(["-0.05", "0.00", "+0.10", "+0.20"])
    cbar.ax.tick_params(labelsize=6.3, length=2)
    cbar.set_label(r"$\Delta$MASE", fontsize=6.7, labelpad=2)

    fig.subplots_adjust(left=0.21, right=0.89, top=0.81, bottom=0.21)
    out = res_root / "tier23_compact_heatmap.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    return out


def plot_tier3_horizon_delta(res_root: Path) -> Path:
    """Appendix Fig.: Per-horizon ΔMASE for 2-stage Huber-Ridge Swiss company model."""
    hb = pd.read_csv(res_root / "tier3" / "tier3_horizon_breakdown.csv")
    sub = hb[(hb["base_tier"] == "ts_only") & (hb["variant"] == "+ Companies: Levels (3)")]

    horizons = [1, 2, 3]
    x = np.arange(len(horizons))
    width = 0.20

    plt.rcParams.update({"font.family": "sans-serif"})
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    ax.axhline(0.0, color="#111111", linewidth=1.0)

    for idx, (m, lbl, col) in enumerate(zip(MODELS, MODEL_LABELS, MODEL_COLORS)):
        vals = [float(sub[(sub["model"] == m) & (sub["h"] == h)]["delta_mase"].iloc[0]) for h in horizons]
        offs = (idx - 1.5) * width
        ax.bar(x + offs, vals, width=width * 0.88, color=col, edgecolor="#222222", linewidth=0.65, label=lbl, zorder=3)
        for hi, (bx, v) in enumerate(zip(x + offs, vals)):
            dx = 0.0
            if hi == 0:
                dx = {"HuberRidge": -0.03, "RandomForest": 0.025, "TiDE": -0.02, "TabPFN_v2": 0.04}[m]
            va, dy = ("bottom", 0.0025) if v >= 0 else ("top", -0.0032)
            if hi == 0 and m == "RandomForest":
                va, dy = "top", -0.0075
            txt = "0.000" if abs(v) < 0.0005 else f"{v:+.3f}"
            ax.text(bx + dx, v + dy, txt, ha="center", va=va, fontsize=7.6, fontweight="bold", color="#111111")

    ax.set_xticks(x)
    ax.set_xticklabels(["h = 1 (2023)", "h = 2 (2024)", "h = 3 (2025)"], fontsize=9.5, fontweight="bold")
    ax.set_ylabel(r"$\Delta$ Mean MASE vs. Level 1" + "\n(negative = improvement)", fontsize=9.0, fontweight="bold")
    ax.set_ylim(-0.082, 0.044)
    ax.tick_params(axis="y", labelsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.95, fontsize=8.5)

    out = res_root / "tier3" / "tier3_horizon_delta.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return out


def plot_tier3_method_comparison(res_root: Path) -> Path:
    """Appendix Fig.: Level-3 strategy ablation (2-stage linear vs. nonlinear vs. direct)."""
    d = res_root / "tier3"
    t3_lin = pd.read_csv(d / "tier3_vs_base_comparison.csv")
    t3_lin = t3_lin[(t3_lin["base_tier"] == "ts_only") & (t3_lin["variant"] == "+ Companies: Levels (3)")].set_index("model")
    t3_nl = pd.read_csv(d / "tier3_nonlinear_comparison.csv")
    t3_nl = t3_nl[(t3_nl["base_tier"] == "ts_only") & (t3_nl["variant"] == "+ Companies: Levels (3)")]
    t3_rf = t3_nl[t3_nl["learner"] == "rf"].set_index("model")
    t3_tp = t3_nl[t3_nl["learner"] == "tabpfn"].set_index("model")
    nl_col = "mase_tier" if "mase_tier" in t3_nl.columns else "nl_mase"  # older exports used nl_mase
    t3_dir = pd.read_csv(d / "tier3_direct_comparison.csv")
    t3_dir = t3_dir[t3_dir["method"] == "Direct Full-Seq + Flag (Levels 3)"].set_index("model")

    series = [
        ("Level 1 (Shares Only)",      [float(t3_lin.loc[m, "mase_base"]) for m in MODELS], "#6e7c8c"),
        ("2-Stage Huber-Ridge (Used)", [float(t3_lin.loc[m, "mase_tier"]) for m in MODELS], "#2ca02c"),
        ("2-Stage Shallow L1 RF",      [float(t3_rf.loc[m, nl_col])      for m in MODELS], "#17becf"),
        ("2-Stage TabPFN v2",          [float(t3_tp.loc[m, nl_col])      for m in MODELS], "#9467bd"),
        ("Direct Full-Seq + Flag",     [float(t3_dir.loc[m, "mase_tier"]) for m in MODELS], "#f28e2b"),
    ]

    plt.rcParams.update({"font.family": "sans-serif"})
    fig, ax = plt.subplots(figsize=(8.6, 3.2))
    x = np.arange(len(MODELS))
    w = 0.155
    best_per_m = [min(s[1][i] for s in series) for i in range(len(MODELS))]

    for si, (lbl, vals, col) in enumerate(series):
        offs = (si - (len(series) - 1) / 2.0) * w
        ax.bar(x + offs, vals, width=w * 0.90, color=col, edgecolor="#222222", linewidth=0.55, label=lbl, zorder=3)
        for mi, (bx, v) in enumerate(zip(x + offs, vals)):
            is_best = abs(v - best_per_m[mi]) < 1e-6
            ax.text(
                bx, v + 0.008, f"{v:.3f}",
                ha="center", va="bottom", fontsize=6.7,
                fontweight="bold" if is_best else "normal",
                color="#146c2e" if is_best else "#222222",
                rotation=90,
            )

    ax.axhline(2.475, color="#111111", linestyle="--", linewidth=1.1, zorder=2)
    ax.text(
        -0.46, 2.482, "Naive = 2.475", fontsize=7.8, fontweight="bold", color="#111111",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.2),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(MODEL_LABELS, fontsize=9.2, fontweight="bold")
    ax.set_ylabel("Mean MASE (lower is better)", fontsize=8.8, fontweight="bold")
    ax.set_ylim(2.38, 2.93)
    ax.tick_params(axis="y", labelsize=8.2)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=5, frameon=False, fontsize=7.6, handlelength=1.2, columnspacing=1.0)

    out = d / "tier3_method_comparison.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return out


def plot_tide_convergence(res_root: Path) -> Path:
    """Appendix Fig.: TiDE train vs. CV validation MASE over epochs 10-500 (L=2/5/5)."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    panel, _ = build_base_share_panel(n_lags=N_LAGS, horizon=HORIZON)
    target_scale = 1000.0
    max_ep = 500
    eval_eps = list(range(10, max_ep + 1, 10))

    tide_bp = {
        "emerging":    {"hidden_dim": 32, "dropout": 0.1, "lr": 0.001, "weight_decay": 0.0001, "epochs": 350},
        "established": {"hidden_dim": 32, "dropout": 0.1, "lr": 0.01,  "weight_decay": 0.0001, "epochs": 350},
        "full":        {"hidden_dim": 32, "dropout": 0.1, "lr": 0.01,  "weight_decay": 0.01,   "epochs": 100},
    }

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 8.5, "axes.titlesize": 9.5})
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.1), constrained_layout=True)

    for ax, rname in zip(axes, WINDOWS):
        n_lags_r = REGIME_N_LAGS[rname]
        fcols = [f"y_lag{k}" for k in range(n_lags_r)]
        feat_ok = panel[fcols].notna().all(axis=1)
        bp = tide_bp[rname]

        tr_curves, va_curves, naive_tr_vals, naive_va_vals = [], [], [], []
        for fi, (vo, horizons) in enumerate(CV_FOLD_SPECS[rname]):
            scale_map = compute_causal_topic_scales(panel, cutoff_year=vo)
            m_any = feat_ok & (panel["target_year_1"] <= vo) & panel["y_t_plus_1"].notna()
            tr_df = panel[m_any].copy()
            X_tr = tr_df[fcols].to_numpy(dtype=np.float32)
            L_tr = X_tr * float(target_scale)
            Y_tr = np.zeros((len(tr_df), HORIZON), dtype=np.float32)
            M_tr = np.zeros((len(tr_df), HORIZON), dtype=np.float32)
            for h in range(1, HORIZON + 1):
                ok = (tr_df[f"target_year_{h}"] <= vo).to_numpy() & tr_df[f"y_t_plus_{h}"].notna().to_numpy()
                Y_tr[ok, h - 1] = tr_df.loc[ok, f"y_t_plus_{h}"].to_numpy(dtype=np.float32) * float(target_scale)
                M_tr[ok, h - 1] = 1.0
            tr_scales = np.array([scale_map[str(tk)] for tk in tr_df["topic_key"]], dtype=float)

            y_lag0_tr = tr_df["y_lag0"].to_numpy(dtype=float)[:, None]
            naive_tr_vals.append(float(np.nanmean(np.where(M_tr > 0.5, np.abs(y_lag0_tr - Y_tr / target_scale) / tr_scales[:, None], np.nan))))

            va_s = panel[(panel["year"] == vo) & feat_ok]
            X_va = va_s[fcols].to_numpy(dtype=np.float32)
            L_va = X_va * float(target_scale)
            tk_va = va_s["topic_key"].to_numpy()
            s_va = np.array([scale_map[str(tk)] for tk in tk_va], dtype=float)
            Y_va_dict = {h: va_s[f"y_t_plus_{h}"].to_numpy(dtype=float) for h in horizons}
            y_lag0_va = va_s["y_lag0"].to_numpy(dtype=float)
            naive_va_vals.append(
                val_topic_metrics(
                    np.concatenate([Y_va_dict[h] for h in horizons]),
                    np.concatenate([y_lag0_va for _ in horizons]),
                    np.concatenate([tk_va for _ in horizons]),
                    np.concatenate([s_va for _ in horizons]),
                )["mase_mean"]
            )

            scaler = StandardScaler()
            X_tr_std = scaler.fit_transform(X_tr).astype(np.float32)
            X_va_std = scaler.transform(X_va).astype(np.float32)

            seed = 42 + fi
            torch.manual_seed(seed)
            np.random.seed(seed)
            if dev.type == "cuda":
                torch.cuda.manual_seed_all(seed)

            model = _build_tide_module(
                n_lags=n_lags_r, n_covs=0, horizon=HORIZON,
                hidden_dim=bp["hidden_dim"], decoder_output_dim=8,
                num_encoder_layers=2, num_decoder_layers=2, dropout=bp["dropout"],
            ).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=bp["lr"], weight_decay=bp["weight_decay"])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_ep, eta_min=bp["lr"] * 0.05)

            t_X, t_L, t_Y, t_M = [torch.from_numpy(a).to(dev) for a in (X_tr_std, L_tr, Y_tr, M_tr)]
            t_X_va, t_L_va = torch.from_numpy(X_va_std).to(dev), torch.from_numpy(L_va).to(dev)

            tr_hist, va_hist = [], []
            for ep in range(1, max_ep + 1):
                model.train()
                opt.zero_grad(set_to_none=True)
                loss = (torch.abs(model(t_X, t_L) - t_Y) * t_M).sum() / t_M.sum().clamp_min(1.0)
                loss.backward()
                opt.step()
                sched.step()
                if ep in eval_eps:
                    model.eval()
                    with torch.no_grad():
                        yh_tr = np.clip(model(t_X, t_L).detach().cpu().numpy() / target_scale, 0.0, 1.0)
                        yh_va = np.clip(model(t_X_va, t_L_va).detach().cpu().numpy() / target_scale, 0.0, 1.0)
                    tr_hist.append(float(np.nanmean(np.where(M_tr > 0.5, np.abs(yh_tr - Y_tr / target_scale) / tr_scales[:, None], np.nan))))
                    va_hist.append(
                        val_topic_metrics(
                            np.concatenate([Y_va_dict[h] for h in horizons]),
                            np.concatenate([yh_va[:, h - 1] for h in horizons]),
                            np.concatenate([tk_va for _ in horizons]),
                            np.concatenate([s_va for _ in horizons]),
                        )["mase_mean"]
                    )
            tr_curves.append(tr_hist)
            va_curves.append(va_hist)

        ax.plot(eval_eps, np.mean(tr_curves, axis=0), "--", color="#1f77b4", lw=1.8, label="TiDE Train MASE")
        ax.plot(eval_eps, np.mean(va_curves, axis=0), "-", color="#d62728", lw=2.0, label="TiDE Val MASE (CV)")
        ax.axhline(float(np.mean(naive_tr_vals)), color="#1f77b4", ls=":", lw=1.2, alpha=0.75, label="Naive Train MASE")
        ax.axhline(float(np.mean(naive_va_vals)), color="#d62728", ls=":", lw=1.2, alpha=0.75, label="Naive Val MASE")
        ax.axvline(bp["epochs"], color="#333333", ls="-.", lw=1.2, label="Selected epoch")
        ax.set_title(f"{rname.capitalize()} ($L={n_lags_r}$, sel. {bp['epochs']} ep)", fontweight="bold")
        ax.set_xlabel("Epoch")
        if rname == "emerging":
            ax.set_ylabel("Mean MASE")
        ax.grid(alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=7.8, bbox_to_anchor=(0.5, -0.09))
    out = res_root / "ts_only" / "tide_convergence_check.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    """Parse arguments and write all report figures into results/ml_share/."""
    parser = argparse.ArgumentParser(description="Generate 300-DPI IEEE report figures.")
    parser.add_argument("--skip-tide", action="store_true", help="Skip retraining TiDE convergence curves.")
    args = parser.parse_args()

    res_root = REPO / "results" / "ml_share"
    for fn in (plot_tier23_compact_heatmap, plot_tier3_horizon_delta, plot_tier3_method_comparison):
        p = fn(res_root)
        print(f"Saved: {p}")
    if not args.skip_tide:
        p = plot_tide_convergence(res_root)
        print(f"Saved: {p}")


if __name__ == "__main__":
    main()
