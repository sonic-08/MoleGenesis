"""Generate scientific plots and Markdown research report from genuine run artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from molgenesis.artifacts import atomic_write_text


def _plot_model_comparison(model_rows: list[dict[str, Any]], out_path: Path) -> None:
    if not model_rows:
        return
    df = pd.DataFrame(model_rows)
    tasks = df["task"].unique().tolist()
    models = df["model"].unique().tolist()

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=130)
    x = np.arange(len(tasks))
    width = 0.8 / max(1, len(models))
    for i, mdl in enumerate(models):
        sub = df[df["model"] == mdl].set_index("task")
        vals = [float(sub.loc[t, "rmse"]) if t in sub.index and sub.loc[t, "rmse"] is not None else 0.0 for t in tasks]
        ax.bar(x + (i - (len(models) - 1) / 2) * width, vals, width=width, label=mdl)

    ax.set_xticks(x)
    ax.set_xticklabels(tasks)
    ax.set_ylabel("Test RMSE (physical units)")
    ax.set_title("Scaffold-Split Test RMSE by Task and Model")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _plot_calibration(pred_df: pd.DataFrame, out_path: Path, task: str) -> None:
    if pred_df.empty:
        return
    fig, ax = plt.subplots(figsize=(5.5, 5.0), dpi=130)
    y = pred_df["target"].to_numpy()
    mu = pred_df["pred_mean"].to_numpy()
    hw = pred_df["pi_half_width"].to_numpy() if "pi_half_width" in pred_df.columns else np.zeros_like(mu)
    in_dom = pred_df["in_domain"].to_numpy(dtype=bool) if "in_domain" in pred_df.columns else np.ones(len(y), dtype=bool)

    has_err = np.isfinite(hw)
    if np.any(in_dom):
        ax.errorbar(
            y[in_dom],
            mu[in_dom],
            yerr=np.where(has_err[in_dom], hw[in_dom], 0.0),
            fmt="o",
            alpha=0.75,
            label="In-domain",
            markersize=4,
        )
    if np.any(~in_dom):
        ax.errorbar(
            y[~in_dom],
            mu[~in_dom],
            yerr=np.where(has_err[~in_dom], hw[~in_dom], 0.0),
            fmt="x",
            alpha=0.85,
            color="crimson",
            label="Out-of-domain",
            markersize=5,
        )

    lims = [min(float(y.min()), float(mu.min())), max(float(y.max()), float(mu.max()))]
    ax.plot(lims, lims, "k--", linewidth=1.0, label="y = x")
    ax.set_xlabel(f"Measured {task}")
    ax.set_ylabel(f"Predicted {task}")
    ax.set_title(f"{task.upper()} Test Predictions & Conformal Intervals")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _plot_pareto(cand_df: pd.DataFrame, out_path: Path) -> None:
    if cand_df.empty:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=130)
    non_par = cand_df[~cand_df["is_pareto"]]
    par = cand_df[cand_df["is_pareto"]]
    if not non_par.empty:
        ax.scatter(non_par["mol_weight"], non_par["pred_solubility"], alpha=0.45, label="Accepted", s=24)
    if not par.empty:
        ax.scatter(par["mol_weight"], par["pred_solubility"], color="darkorange", edgecolor="k", label="Pareto front", s=55)
    ax.set_xlabel("Molecular Weight (Da)")
    ax.set_ylabel("Predicted Solubility (log10 mol/L)")
    ax.set_title("Discovered Candidates: Solubility vs Molecular Weight")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _plot_benchmark(bench_df: pd.DataFrame, out_path: Path) -> None:
    if bench_df.empty:
        return
    agg = bench_df.groupby("method", as_index=False)["hypervolume"].agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(7.0, 4.2), dpi=130)
    yerr = agg["std"].fillna(0.0).to_numpy()
    ax.bar(agg["method"], agg["mean"], yerr=yerr, capsize=4, color="#3b82f6")
    ax.set_ylabel("Hypervolume (higher is better)")
    ax.set_title("Search Method Comparison (Equal Evaluation Budget)")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def generate_research_report(workdir: str | Path, run_dir: str | Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """Assemble plots and Markdown research report from run artifacts."""
    wd = Path(workdir)
    rd = Path(run_dir)
    plots_dir = rd / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    primary_task = cfg["data"]["primary_task"]
    tasks = list(cfg["data"]["tasks"])
    seed = int(cfg["seed"])

    data_manifest_p = wd / "data" / "data_manifest.json"
    data_manifest = json.loads(data_manifest_p.read_text(encoding="utf-8")) if data_manifest_p.exists() else {}

    # Collect model comparison rows
    model_rows: list[dict[str, Any]] = []
    for task in tasks:
        base_m_path = rd / "metrics" / task / "baseline" / f"{seed}.json"
        if base_m_path.exists():
            bm = json.loads(base_m_path.read_text(encoding="utf-8"))
            for mname, mvals in bm.get("models", {}).items():
                t = mvals.get("test", {})
                model_rows.append({"task": task, "model": mname, "mae": t.get("mae"), "rmse": t.get("rmse"), "r2": t.get("r2"), "n": t.get("n")})

        gnn_m_path = rd / "metrics" / task / "gnn" / f"{seed}.json"
        if gnn_m_path.exists():
            gm = json.loads(gnn_m_path.read_text(encoding="utf-8"))
            t = gm.get("test", {})
            model_rows.append({"task": task, "model": "gnn_ensemble", "mae": t.get("mae"), "rmse": t.get("rmse"), "r2": t.get("r2"), "n": t.get("n")})

    _plot_model_comparison(model_rows, plots_dir / "model_comparison.png")

    cal_path = rd / "calibration" / f"{primary_task}_calibration.json"
    cal_data = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.exists() else {}
    cal_pred_path = rd / "predictions" / f"{primary_task}_calibrated_test.csv"
    if cal_pred_path.exists():
        _plot_calibration(pd.read_csv(cal_pred_path), plots_dir / "calibration_coverage.png", primary_task)

    vae_eval_path = rd / "generation" / "vae_eval.json"
    vae_eval = json.loads(vae_eval_path.read_text(encoding="utf-8")) if vae_eval_path.exists() else {}

    cand_path = rd / "discovery" / "candidates.csv"
    cand_df = pd.read_csv(cand_path) if cand_path.exists() else pd.DataFrame()
    _plot_pareto(cand_df, plots_dir / "pareto_front.png")

    bench_path = rd / "benchmark" / "summary.csv"
    bench_df = pd.read_csv(bench_path) if bench_path.exists() else pd.DataFrame()
    _plot_benchmark(bench_df, plots_dir / "benchmark_hypervolume.png")

    # Build Markdown report
    lines: list[str] = [
        "# MOLGENESIS Research Report",
        "",
        f"- **Profile**: `{cfg.get('profile')}`",
        f"- **Run ID**: `{rd.name}`",
        f"- **Primary Task**: `{primary_task}`",
        f"- **Seed**: `{seed}`",
        "",
        "## 1. Dataset & Leakage Audit",
        "",
    ]
    for task, ts in data_manifest.get("tasks", {}).items():
        audit = ts.get("split_audit", {})
        lines.append(
            f"- **{task}**: dedup={ts.get('dedup_rows')}, splits={audit.get('counts')}, leakage={audit.get('leakage_detected')}"
        )
    if "generator" in data_manifest:
        gen = data_manifest["generator"]
        lines.append(
            f"- **generator (MOSES)**: count={gen.get('count')}, excluded_smiles={gen.get('excluded_heldout_smiles_overlap')}, excluded_scaffolds={gen.get('excluded_heldout_scaffold_overlap')}"
        )

    lines.extend(["", "## 2. Property Prediction Comparison (Scaffold Test Split)", ""])
    if model_rows:
        lines.append("| Task | Model | N | MAE | RMSE | R2 |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for r in model_rows:
            r2_s = f"{r['r2']:.4f}" if r["r2"] is not None else "N/A"
            lines.append(f"| {r['task']} | {r['model']} | {r['n']} | {r['mae']:.4f} | {r['rmse']:.4f} | {r2_s} |")

    lines.extend(["", "## 3. Uncertainty Calibration & Applicability Domain", ""])
    if cal_data:
        cinfo = cal_data.get("calibrator", {})
        teval = cal_data.get("test_evaluation", {})
        lines.append(f"- Conformal available: `{cinfo.get('available')}` (n_cal={cinfo.get('n_cal')}, reason={cinfo.get('reason')})")
        lines.append(f"- Nominal coverage: `{teval.get('nominal_coverage')}`, Observed test coverage: `{teval.get('observed_coverage')}`")
        lines.append(f"- Mean interval width: `{teval.get('mean_interval_width')}`")

    lines.extend(["", "## 4. SELFIES VAE Generation", ""])
    if vae_eval:
        vg = vae_eval.get("vae_generation", {})
        lines.append(f"- Samples: {vg.get('n_samples')}, Valid: {vg.get('valid_count')}, Accepted: {vg.get('domain_accepted_count')}, Unique accepted: {vg.get('unique_accepted_count')}, Novel: {vg.get('novel_accepted_count')}")

    lines.extend(["", "## 5. Search Method Benchmark", ""])
    if not bench_df.empty:
        cols = ["method", "seed", "attempted_evals", "unique_accepted", "pareto_count", "hypervolume", "wall_time_sec"]
        sub = bench_df[cols]
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("|" + "|".join(["---"] * len(cols)) + "|")
        for _, row in sub.iterrows():
            vals = [
                f"{row[c]:.4f}" if isinstance(row[c], float) else str(row[c])
                for c in cols
            ]
            lines.append("| " + " | ".join(vals) + " |")

    lines.extend([
        "",
        "## 6. Scientific Limitations & Scope",
        "",
        "- Generated candidates are unverified computational hypotheses, not experimentally validated molecules.",
        "- Conformal coverage holds marginally under exchangeability and is NOT guaranteed under scaffold shift or optimization-induced selection.",
        "- Structural domain filters do not prove safety, non-toxicity, synthesizability, or patent novelty.",
    ])

    report_path = rd / "report.md"
    atomic_write_text(report_path, "\n".join(lines) + "\n")
    return {"report_path": str(report_path), "plots_dir": str(plots_dir)}
