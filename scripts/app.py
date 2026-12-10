"""Read-only results explorer: static HTML dashboard export and optional local Gradio UI."""

from __future__ import annotations

import argparse
import base64
import html
import json
from pathlib import Path
from typing import Any

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw

from molgenesis.artifacts import RunManifest, atomic_write_text, resolve_run_dir
from molgenesis.config import config_hash, load_config
from molgenesis.runtime import configure_logging


def _smiles_to_svg_data_uri(smiles: str, width: int = 180, height: int = 120) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        drawer = Draw.rdMolDraw2D.MolDraw2DSVG(width, height)
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        svg = drawer.GetDrawingText()
        b64 = base64.b64encode(svg.encode("utf-8")).decode("ascii")
        return f"data:image/svg+xml;base64,{b64}"
    except Exception:
        return None


def _img_to_data_uri(path: Path) -> str | None:
    if not path.exists():
        return None
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_static_dashboard_html(workdir: str | Path, run_dir: str | Path, cfg: dict[str, Any]) -> Path:
    """Build a self-contained static HTML dashboard from genuine run artifacts."""
    rd = Path(run_dir)
    wd = Path(workdir)
    primary_task = cfg["data"]["primary_task"]
    seed = int(cfg["seed"])

    manifest_p = rd / "manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.exists() else {}

    data_manifest_p = wd / "data" / "data_manifest.json"
    data_manifest = json.loads(data_manifest_p.read_text(encoding="utf-8")) if data_manifest_p.exists() else {}

    cand_p = rd / "discovery" / "candidates.csv"
    cand_df = pd.read_csv(cand_p) if cand_p.exists() else pd.DataFrame()

    bench_p = rd / "benchmark" / "summary.csv"
    bench_df = pd.read_csv(bench_p) if bench_p.exists() else pd.DataFrame()

    cal_p = rd / "calibration" / f"{primary_task}_calibration.json"
    cal_data = json.loads(cal_p.read_text(encoding="utf-8")) if cal_p.exists() else {}

    # Build candidate table rows (Pareto first, up to 50)
    cand_rows_html: list[str] = []
    if not cand_df.empty:
        ordered = cand_df.sort_values(["is_pareto", "pred_solubility"], ascending=[False, False]).head(50)
        for _, row in ordered.iterrows():
            smi = str(row["canonical_smiles"])
            svg_uri = _smiles_to_svg_data_uri(smi)
            img_tag = f'<img src="{svg_uri}" alt="2D" width="140"/>' if svg_uri else "N/A"
            if bool(row.get("interval_available", False)) and pd.notna(row.get("pi_lower")):
                pi_str = f"[{row['pi_lower']:.2f}, {row['pi_upper']:.2f}]"
            else:
                pi_str = "Unavailable"
            cand_rows_html.append(
                "<tr>"
                f"<td>{img_tag}</td>"
                f"<td><code>{html.escape(smi)}</code></td>"
                f"<td>{row['pred_solubility']:.3f} {html.escape(str(row.get('pred_unit', '')))}</td>"
                f"<td>{html.escape(pi_str)}</td>"
                f"<td>{row['mol_weight']:.1f}</td>"
                f"<td>{row['max_train_tanimoto']:.3f} ({'In-domain' if row['in_domain'] else 'OOD'})</td>"
                f"<td>{'Yes' if row['is_pareto'] else 'No'}</td>"
                f"<td>{'Novel' if row['novel_vs_dataset'] else 'Known'}</td>"
                f"<td>{html.escape(str(row.get('model_id', '')))}</td>"
                f"<td>{html.escape(str(row.get('verification_status', 'unverified_hypothesis')))}</td>"
                "</tr>"
            )
    else:
        cand_rows_html.append('<tr><td colspan="10">No accepted candidates found in this run.</td></tr>')

    plot_tags: list[str] = []
    for pname in ("model_comparison.png", "calibration_coverage.png", "pareto_front.png", "benchmark_hypervolume.png"):
        uri = _img_to_data_uri(rd / "plots" / pname)
        if uri:
            plot_tags.append(
                f'<div class="card"><h3>{html.escape(pname)}</h3><img src="{uri}" style="max-width:100%;"/></div>'
            )

    bench_html = bench_df.to_html(index=False, escape=True) if not bench_df.empty else "<p>No benchmark summary available.</p>"
    cal_summary = html.escape(json.dumps(cal_data.get("test_evaluation", {}), indent=2)) if cal_data else "Unavailable"

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>MOLGENESIS Results Dashboard — {html.escape(rd.name)}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 24px; background: #f8fafc; color: #0f172a; }}
  h1, h2 {{ color: #1e293b; }}
  .banner {{ background: #fef3c7; border-left: 4px solid #d97706; padding: 12px 16px; margin-bottom: 20px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 16px; margin-bottom: 24px; }}
  .card {{ background: white; border: 1px solid #e2e8f0; border-radius: 8px; padding: 16px; }}
  table {{ border-collapse: collapse; width: 100%; background: white; font-size: 13px; }}
  th, td {{ border: 1px solid #e2e8f0; padding: 8px; text-align: left; vertical-align: middle; }}
  th {{ background: #f1f5f9; }}
  code {{ word-break: break-all; }}
</style>
</head>
<body>
  <h1>MOLGENESIS — Results Explorer</h1>
  <div class="banner">
    <strong>Research Disclaimer:</strong> All generated structures and property predictions are unverified computational hypotheses for educational physicochemical screening. Conformal intervals are marginal under exchangeability and are not safety probabilities.
  </div>

  <div class="grid">
    <div class="card">
      <h2>Run Provenance</h2>
      <p><strong>Run ID:</strong> {html.escape(rd.name)}</p>
      <p><strong>Profile:</strong> {html.escape(str(cfg.get('profile')))}</p>
      <p><strong>Primary Task:</strong> {html.escape(primary_task)}</p>
      <p><strong>Seed:</strong> {seed}</p>
      <p><strong>Config Hash:</strong> <code>{html.escape(str(manifest.get('config_hash', ''))[:16])}</code></p>
    </div>
    <div class="card">
      <h2>Calibration Summary ({html.escape(primary_task)})</h2>
      <pre>{cal_summary}</pre>
    </div>
  </div>

  <h2>Diagnostic Plots</h2>
  <div class="grid">
    {''.join(plot_tags) if plot_tags else '<p>No plots generated yet.</p>'}
  </div>

  <h2>Search Benchmark Summary</h2>
  {bench_html}

  <h2>Discovered Candidates (Top 50)</h2>
  <table>
    <thead>
      <tr>
        <th>2D Structure</th><th>Canonical SMILES</th><th>Pred. Solubility</th>
        <th>Conformal PI</th><th>MW (Da)</th><th>Domain (Max Tanimoto)</th>
        <th>Pareto</th><th>Novelty</th><th>Model ID</th><th>Status</th>
      </tr>
    </thead>
    <tbody>
      {''.join(cand_rows_html)}
    </tbody>
  </table>
</body>
</html>
"""
    out_path = rd / "dashboard.html"
    atomic_write_text(out_path, doc)
    return out_path


def launch_gradio_app(workdir: str | Path, run_dir: str | Path, cfg: dict[str, Any]) -> None:
    """Launch a read-only local Gradio explorer for the run artifacts."""
    import gradio as gr

    rd = Path(run_dir)
    cand_p = rd / "discovery" / "candidates.csv"
    cand_df = pd.read_csv(cand_p) if cand_p.exists() else pd.DataFrame()
    report_p = rd / "report.md"
    report_md = report_p.read_text(encoding="utf-8") if report_p.exists() else "Report not yet generated."

    with gr.Blocks(title="MOLGENESIS Results Explorer") as demo:
        gr.Markdown("# MOLGENESIS — Read-Only Results Explorer")
        gr.Markdown(
            "> **Note:** Generated molecules are unverified computational hypotheses. "
            "No arbitrary target optimization is exposed in this read-only explorer."
        )
        with gr.Tab("Research Report"):
            gr.Markdown(report_md)
        with gr.Tab("Candidates"):
            gr.Dataframe(value=cand_df.head(100), interactive=False)
        with gr.Tab("Plots"):
            for pname in ("model_comparison.png", "calibration_coverage.png", "pareto_front.png", "benchmark_hypervolume.png"):
                p = rd / "plots" / pname
                if p.exists():
                    gr.Image(value=str(p), label=pname)

    demo.launch(share=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="Export static HTML dashboard or launch local Gradio explorer.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--workdir", type=str, required=True, help="Working directory.")
    parser.add_argument("--export-html", action="store_true", help="Export static dashboard.html.")
    parser.add_argument("--serve", action="store_true", help="Launch local read-only Gradio UI.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_dir = resolve_run_dir(args.workdir)
    logger = configure_logging(run_dir / "logs" / "app.log")
    manifest = RunManifest.load_or_create(
        run_dir, config_hash_val=config_hash(cfg), seed=int(cfg["seed"]), device="cpu"
    )

    out_path = build_static_dashboard_html(args.workdir, run_dir, cfg)
    logger.info("Static HTML dashboard exported to %s", out_path)
    manifest.complete_stage("export_html", outputs={"dashboard_html": out_path})

    if args.serve:
        launch_gradio_app(args.workdir, run_dir, cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
