"""Phase 11 CLI: Build self-contained offline dashboard_phase2.html from recorded Phase 2 outputs."""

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

from molgenesis.artifacts import atomic_write_text
from molgenesis.config import load_config
from molgenesis.runtime import configure_logging


def _smiles_to_svg_uri(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        d = Draw.rdMolDraw2D.MolDraw2DSVG(160, 110)
        d.DrawMolecule(mol)
        d.FinishDrawing()
        b64 = base64.b64encode(d.GetDrawingText().encode("utf-8")).decode("ascii")
        return f"data:image/svg+xml;base64,{b64}"
    except Exception:
        return None


def _img_uri(path: Path) -> str | None:
    if not path.exists():
        return None
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _table_or_missing(path: Path, max_rows: int = 100) -> str:
    if not path.exists():
        return "<p class='missing'>Not available — stage not executed.</p>"
    df = pd.read_csv(path)
    if df.empty:
        return "<p class='missing'>Available file is empty (0 rows).</p>"
    return df.head(max_rows).to_html(index=False, escape=True)


def build_dashboard_phase2(workdir: str | Path, cfg: dict[str, Any]) -> Path:
    """Build offline 7-tab dashboard_phase2.html without dummy data."""
    wd = Path(workdir)
    p2 = wd / "phase2"
    plots_dir = p2 / "plots"

    audit_p = wd / "phase2_audit" / "phase2_baseline_metrics.json"
    split_p = wd / "phase2_audit" / "split_manifest_phase2.json"
    hyp_p = p2 / "hypotheses_summary.json"
    manifest_p = p2 / "final_manifest.json"
    cand_p = p2 / "verification" / "phase2_candidates.csv"
    cal_p = p2 / "calibration" / f"{cfg['data']['primary_task']}_calibration_phase2.json"

    audit_txt = html.escape(audit_p.read_text(encoding="utf-8")) if audit_p.exists() else "Not available — stage not executed."
    split_txt = html.escape(split_p.read_text(encoding="utf-8")) if split_p.exists() else "Not available — stage not executed."
    hyp_data = json.loads(hyp_p.read_text(encoding="utf-8")) if hyp_p.exists() else {}
    manifest_data = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.exists() else {}
    cal_data = json.loads(cal_p.read_text(encoding="utf-8")) if cal_p.exists() else {}

    # Candidate rows with sanitized text and 2D SVG
    cand_rows_html = []
    if cand_p.exists():
        cdf = pd.read_csv(cand_p).head(100)
        for _, r in cdf.iterrows():
            smi = str(r["canonical_smiles"])
            svg = _smiles_to_svg_uri(smi)
            img = f'<img src="{svg}" alt="2D molecule" width="130"/>' if svg else "N/A"
            pi = (
                f"[{r['interval_lower']:.2f}, {r['interval_upper']:.2f}]"
                if pd.notna(r.get("interval_lower")) and pd.notna(r.get("interval_upper"))
                else "ABSTAIN / Unavailable"
            )
            st = str(r.get("domain_status", "unsupported"))
            badge = f'<span class="badge badge-{html.escape(st)}">{html.escape(st)}</span>'
            warn = html.escape(str(r.get("warnings", ""))) if pd.notna(r.get("warnings")) else ""
            cand_rows_html.append(
                "<tr class='cand-row' "
                f"data-domain='{html.escape(st)}' "
                f"data-smiles='{html.escape(smi.lower())}' "
                f"data-feasible='{str(bool(r.get('pareto_feasible', False))).lower()}'>"
                f"<td>{img}</td>"
                f"<td><code>{html.escape(smi)}</code></td>"
                f"<td>{r['pred_logS']:.3f} {html.escape(str(r.get('pred_logS_unit', 'log10(mol/L)')))}</td>"
                f"<td>{html.escape(pi)}</td>"
                f"<td>{r.get('mol_weight', 0.0):.1f} Da</td>"
                f"<td>{badge} ({r.get('domain_similarity', 0.0):.3f})</td>"
                f"<td>{html.escape(str(r.get('verification_tier', 'Tier 0')))}</td>"
                f"<td>{'Yes' if r.get('pareto_feasible') else 'No'} / {'Yes' if r.get('is_pareto') else 'No'}</td>"
                f"<td>{warn}</td>"
                "</tr>"
            )
    else:
        cand_rows_html.append("<tr><td colspan='9'>Not available — stage not executed.</td></tr>")

    def _plot_card(fname: str, title: str) -> str:
        uri = _img_uri(plots_dir / fname)
        if not uri:
            return f"<div class='card'><h3>{html.escape(title)}</h3><p class='missing'>Not available — stage not executed.</p></div>"
        return f"<div class='card'><h3>{html.escape(title)}</h3><img src='{uri}' alt='{html.escape(title)}' style='max-width:100%;'/></div>"

    hyp_items = "".join(f"<li><strong>{html.escape(k)}:</strong> {html.escape(str(v))}</li>" for k, v in hyp_data.items())
    if not hyp_items:
        hyp_items = "<li>Not available — stage not executed.</li>"

    cal_table = (
        pd.DataFrame(cal_data.get("comparisons", [])).drop(columns=["calibrator_state"], errors="ignore").to_html(index=False, escape=True)
        if cal_data.get("comparisons")
        else "<p class='missing'>Not available — stage not executed.</p>"
    )

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>MOLGENESIS Phase 2 Dashboard</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 0; background: #f8fafc; color: #0f172a; }}
  header {{ background: #0f172a; color: #f8fafc; padding: 16px 24px; }}
  nav {{ display: flex; flex-wrap: wrap; gap: 8px; background: #1e293b; padding: 8px 24px; }}
  nav button {{ background: #334155; color: #f8fafc; border: none; padding: 8px 14px; border-radius: 6px; cursor: pointer; }}
  nav button.active {{ background: #2563eb; }}
  main {{ padding: 20px 24px; }}
  .tab {{ display: none; }}
  .tab.active {{ display: block; }}
  .banner {{ background: #fef3c7; border-left: 4px solid #d97706; padding: 12px 16px; margin-bottom: 16px; }}
  .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 16px; margin-bottom: 16px; overflow-x: auto; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 13px; background: #fff; }}
  th, td {{ border: 1px solid #e2e8f0; padding: 8px; text-align: left; }}
  th {{ background: #f1f5f9; }}
  .badge {{ padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
  .badge-supported {{ background: #dcfce7; color: #166534; }}
  .badge-borderline {{ background: #fef9c3; color: #854d0e; }}
  .badge-unsupported {{ background: #fee2e2; color: #991b1b; }}
  .missing {{ color: #64748b; font-style: italic; }}
  code {{ word-break: break-all; }}
</style>
</head>
<body>
<header>
  <h1>MOLGENESIS — Phase 2 Scientific Results Explorer</h1>
  <p>Profile: {html.escape(str(cfg.get('profile')))} | Primary Task: {html.escape(str(cfg['data']['primary_task']))}</p>
</header>
<nav role="tablist">
  <button class="active" onclick="showTab('overview', this)">1. Overview</button>
  <button onclick="showTab('predictors', this)">2. Predictors</button>
  <button onclick="showTab('generator', this)">3. Generator</button>
  <button onclick="showTab('optimization', this)">4. Optimization</button>
  <button onclick="showTab('candidates', this)">5. Candidate Explorer</button>
  <button onclick="showTab('registry', this)">6. Experiment Registry</button>
  <button onclick="showTab('conclusions', this)">7. Research Conclusions</button>
</nav>
<main>
  <div class="banner">
    <strong>Scientific Scope Notice:</strong> Predicted solubilities and candidate structures are unverified computational hypotheses. Out-of-domain structures carry explicit abstention warnings.
  </div>

  <section id="overview" class="tab active">
    <div class="card"><h2>Data &amp; Leakage Audit</h2><pre>{split_txt}</pre></div>
    <div class="card"><h2>Legacy Run (run_20261211_033004) Audit</h2><pre>{audit_txt}</pre></div>
  </section>

  <section id="predictors" class="tab">
    <div class="card"><h2>Test Metrics Across Tasks &amp; Models</h2>{_table_or_missing(p2 / 'predictors' / 'predictor_comparison.csv')}</div>
    {_plot_card('predictors_comparison_phase2.png', 'Predictor Test MAE Comparison')}
    <div class="card"><h2>Conformal Calibration &amp; Domain Stratification</h2>{cal_table}</div>
    {_plot_card('calibration_coverage_phase2.png', 'Calibration Reliability Plot')}
  </section>

  <section id="generator" class="tab">
    <div class="card"><h2>Generator Benchmark (Greedy vs Stochastic vs AR LM vs Resampling)</h2>{_table_or_missing(p2 / 'generator' / 'generator_benchmark.csv')}</div>
    {_plot_card('generator_diversity_phase2.png', 'Generator Validity vs Uniqueness')}
  </section>

  <section id="optimization" class="tab">
    <div class="card"><h2>Fair Search Benchmark (Protocols A &amp; B)</h2>{_table_or_missing(p2 / 'search' / 'benchmark_summary_phase2.csv')}</div>
    {_plot_card('hv_vs_calls_phase2.png', 'Feasible Hypervolume vs Unique Predictor Calls')}
    {_plot_card('pareto_feasible_phase2.png', 'Feasible Pareto Front by Domain Status')}
    <div class="card"><h2>Ablation Results</h2>{_table_or_missing(p2 / 'ablations' / 'ablation_results_phase2.csv')}</div>
  </section>

  <section id="candidates" class="tab">
    <div class="card">
      <h2>Candidate Explorer (Up to 100 Unique Candidates)</h2>
      <label>Filter SMILES: <input id="smiFilter" type="text" oninput="filterCands()" placeholder="e.g. O=C"/></label>
      <label>Domain:
        <select id="domFilter" onchange="filterCands()">
          <option value="all">All</option>
          <option value="supported">Supported</option>
          <option value="borderline">Borderline</option>
          <option value="unsupported">Unsupported</option>
        </select>
      </label>
      <label><input id="feasOnly" type="checkbox" onchange="filterCands()"/> Feasible only</label>
    </div>
    <div class="card">
      <table>
        <thead>
          <tr><th>2D</th><th>SMILES</th><th>Predicted logS</th><th>Conformal PI</th><th>MW</th><th>Domain (Sim)</th><th>Tier</th><th>Feasible / Pareto</th><th>Warnings</th></tr>
        </thead>
        <tbody>{''.join(cand_rows_html)}</tbody>
      </table>
    </div>
  </section>

  <section id="registry" class="tab">
    <div class="card"><h2>Provenance &amp; Artifacts</h2><pre>{html.escape(json.dumps(manifest_data, indent=2)[:12000]) if manifest_data else 'Not available — stage not executed.'}</pre></div>
  </section>

  <section id="conclusions" class="tab">
    <div class="card"><h2>Prespecified Hypotheses (H1–H4)</h2><ul>{hyp_items}</ul></div>
  </section>
</main>
<script>
function showTab(id, btn) {{
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('nav button').forEach(b => b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
}}
function filterCands() {{
  const smi = document.getElementById('smiFilter').value.toLowerCase();
  const dom = document.getElementById('domFilter').value;
  const feas = document.getElementById('feasOnly').checked;
  document.querySelectorAll('.cand-row').forEach(row => {{
    const okSmi = !smi || row.dataset.smiles.includes(smi);
    const okDom = dom === 'all' || row.dataset.domain === dom;
    const okFeas = !feas || row.dataset.feasible === 'true';
    row.style.display = (okSmi && okDom && okFeas) ? '' : 'none';
  }});
}}
</script>
</body>
</html>
"""
    out_path = p2 / "dashboard_phase2.html"
    atomic_write_text(out_path, page)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Build offline Phase 2 HTML dashboard.")
    parser.add_argument("--config", type=str, default="configs/phase2_smoke.yaml", help="Path to Phase 2 YAML config.")
    parser.add_argument("--workdir", type=str, required=True, help="Working directory.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger = configure_logging()
    out = build_dashboard_phase2(args.workdir, cfg)
    logger.info("Phase 2 offline dashboard exported to %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
