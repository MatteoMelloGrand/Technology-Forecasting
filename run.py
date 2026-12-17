"""Reproduce the forecasting results of the report with one command.

Usage (from the repository root):
    python run.py            quick: regenerate the report figures from the committed results/
                             and print the Level-1 table (Table I). Under a minute, no GPU needed.
    python run.py --full     full rerun: move the committed results/ to results_reference/,
                             execute the baseline and Level 1-3 notebooks from scratch, the
                             sensitivity scripts and the figures, then compare the new numbers
                             with the reference. About 3 hours on one A100 GPU.
    python run.py --full --resume
                             continue an interrupted full run: keep the new results/ (Level 2/3
                             reuse the outputs that already exist) and compare at the end.

Executed copies of the notebooks are written to runs/ (git-ignored), so the committed notebooks
are never modified. Step runtimes are saved to runs/timings.csv.
The data-building notebooks (TMM / OpenAlex / LLM) are not run: they need lab access and their
outputs are committed in data/ (see README, Section 2).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
RESULTS = REPO / "results"
REFERENCE = REPO / "results_reference"
RUNS = REPO / "runs"

NOTEBOOKS = [  # executed in this order; each step reads the outputs of the previous ones
    "notebooks/baselines_share.ipynb",        # Naive, AutoETS, Holt damped, ARIMA
    "notebooks/ml_models_share.ipynb",        # Level 1 (code name: Tier 1, ts_only)
    "notebooks/ml_models_share_tier2.ipynb",  # Level 2 (publication features)
    "notebooks/ml_models_share_tier3.ipynb",  # Level 3 (two-stage company residual model)
]
SCRIPTS = [
    ["scripts/lag_cv_sensitivity.py"],        # Appendix G, lag sweep
    ["scripts/m_sensitivity.py"],             # Appendix G, m sweep
]
SUMMARIES = {  # tables compared after a full run: file -> key columns identifying a row
    "share/share_benchmark_summary.csv": ["window", "model"],
    "ml_share/ts_only/tier1_summary_292.csv": ["window", "model"],
    "ml_share/tier2_6col_summary.csv": ["window", "model", "feature_set"],
    "ml_share/tier3/tier3_summary_full.csv": ["base_tier", "variant_tag", "model"],
}
TOLERANCE = 0.01  # MASE differences above this are listed row by row


def run_step(name: str, cmd: list[str], timings: list[tuple[str, float]]) -> None:
    """Run one command from the repository root, stop on failure, record its runtime."""
    print(f"\n=== {name} ===", flush=True)
    t0 = time.time()
    subprocess.run(cmd, cwd=REPO, check=True)
    dt = time.time() - t0
    timings.append((name, dt))
    print(f"--- {name}: {dt / 60:.1f} min", flush=True)


def execute_notebook(path: str, timings: list[tuple[str, float]]) -> None:
    """Execute a notebook headless into runs/, leaving the committed notebook unchanged."""
    cmd = [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
           "--ExecutePreprocessor.timeout=-1", "--output-dir", str(RUNS), path]
    run_step(path, cmd, timings)


def print_table_one() -> None:
    """Print Level-1 Mean / Median MASE per regime and model (report Table I)."""
    import pandas as pd

    df = pd.read_csv(RESULTS / "ml_share/ts_only/tier1_summary_292.csv")
    table = df.pivot_table(index="model", columns="window", values=["mase_mean", "mase_median"])
    order = [w for w in ["emerging", "established", "full"] if w in df.window.unique()]
    print("\nLevel-1 MASE across 292 topics (report Table I):")
    print(table.reindex(columns=order, level=1).round(3).to_string())


def compare_with_reference() -> None:
    """Compare mean/median MASE of the new and reference summary tables, row by row on keys."""
    import pandas as pd

    print("\n=== Comparison with the committed results (results_reference/) ===")
    for rel, keys in SUMMARIES.items():
        new_p, ref_p = RESULTS / rel, REFERENCE / rel
        if not (new_p.exists() and ref_p.exists()):
            print(f"{rel}: missing ({'new' if not new_p.exists() else 'reference'})")
            continue
        cols = ["mase_mean", "mase_median"]
        new = pd.read_csv(new_p).set_index(keys)[cols]
        ref = pd.read_csv(ref_p).set_index(keys)[cols]
        both = new.merge(ref, left_index=True, right_index=True, suffixes=("_new", "_ref"))
        for c in cols:
            both[f"{c}_diff"] = (both[f"{c}_new"] - both[f"{c}_ref"]).abs()
        worst = both[[f"{c}_diff" for c in cols]].max(axis=1)
        print(f"{rel}: {len(both)} rows matched ({len(new)} new, {len(ref)} reference), "
              f"max |MASE difference| = {worst.max():.4f}")
        off = both[worst > TOLERANCE]
        if len(off):
            print(off.round(4).to_string())


def main() -> None:
    """Run the quick check or the full rerun."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--full", action="store_true", help="recompute all results from data/")
    parser.add_argument("--resume", action="store_true",
                        help="with --full: continue an interrupted run instead of starting over")
    args = parser.parse_args()
    RUNS.mkdir(exist_ok=True)
    timings: list[tuple[str, float]] = []

    if args.full:
        if args.resume:
            if not REFERENCE.exists():
                sys.exit(f"--resume needs {REFERENCE.name}/ from an earlier --full run.")
            print(f"Resuming: keeping results/, reference in {REFERENCE.name}/.")
        elif REFERENCE.exists():
            sys.exit(f"{REFERENCE.name}/ already exists: use --resume, or restore it to results/ first.")
        elif RESULTS.exists():
            shutil.move(RESULTS, REFERENCE)
            print(f"Moved the committed results/ to {REFERENCE.name}/ for comparison.")
        for nb in NOTEBOOKS:
            execute_notebook(nb, timings)
        for script in SCRIPTS:
            run_step(script[0], [sys.executable, "-u", *script], timings)  # -u: live progress in logs
        run_step("report figures", [sys.executable, "-u", "scripts/generate_report_figures.py"], timings)
    else:
        run_step("report figures (from saved results)",
                 [sys.executable, "scripts/generate_report_figures.py", "--skip-tide"], timings)

    print_table_one()
    if args.full:
        compare_with_reference()

    lines = ["step,minutes"] + [f"{n},{t / 60:.2f}" for n, t in timings]
    (RUNS / "timings.csv").write_text("\n".join(lines) + "\n")
    print(f"\nTimings saved to {RUNS / 'timings.csv'}")


if __name__ == "__main__":
    main()
