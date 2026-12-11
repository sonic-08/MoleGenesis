"""Phase 3-J CLI: Build offline self-contained dashboard_phase3.html from Phase 3 artifacts."""

from __future__ import annotations

import argparse
import base64
import html
import json
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw

from molgenesis.artifacts import atomic_write_text
from molgenesis.runtime import configure_logging


def _svg_uri(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        d = Draw.rdMolDraw2D.MolDraw2DSVG(150, 100)
        d.DrawMolecule(mol)
        d.FinishDrawing()
        return "data:image/svg+xml;base64," + base64.b64encode(d.GetDrawingText().encode("utf-8")).decode("ascii")
    except Exception:
        return None


def _img_uri(p: Path) -> str | None:
    if not p.exists():
        return None
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def _safe_table(p: Path, max_rows: int = 80) -> str:
    if not p.exists():
        return "<p class='na'>Not available — stage not executed.</p>"
    df = pd.read_csv(p).fillna("Not available")
    if df.empty:
        return "<p class='na'>Not available (0 rows).</p>"
    return df.head(max_rows).to_html(index=False, escape=True)


def build_dashboard_phase3(run_root: Path, output_html: Path) -> Path:
    """Build 7-tab offline HTML dashboard reconciling all Phase 3 artifacts."""
    hyp_p = run_root / "reports" / "hypotheses_outcomes.json"
    hyp = json.loads(hyp_p.read_text(encoding="utf-8")) if hyp_p.exists() else {}
    sl_sum_p = run_root / "shortlist" / "shortlist_summary.json"
    sl_sum = json.loads(sl_sum_p.read_text(encoding="utf-8")) if sl_sum_p.exists() else {}
    snap_p = run_root / "manifests" / "phase2_snapshot_manifest.json"
    snap = json.loads(snap_p.read_text(encoding="utf-8")) if snap_p.exists() else {}

    # Candidate Explorer rows (prioritize validation_priority + exploration_shortlist)
    sl_p = run_root / "shortlist" / "exploration_shortlist.csv"
    cand_rows = []
    if sl_p.exists():
        df = pd.read_csv(sl_p).head(50)
        for _, r in df.iterrows():
            smi = str(r["canonical_smiles"])
            svg = _svg_uri(smi)
            img = f"<img src='{svg}' alt='2D' width='120'/>" if svg else "Not available"
            lo, hi = r.get("interval_lower"), r.get("interval_upper")
            pi_str = f"[{lo:.2f}, {hi:.2f}]" if pd.notna(lo) and pd.notna(hi) else "Not available"
            ev = str(r.get("evidence_class", "E0_COMPUTATIONAL_ONLY"))
            badge_cls = "badge-ext" if ev == "E4_EXPERIMENTAL_MEASUREMENT" else "badge-hyp"
            meas = f"{r['measured_logS']:.3f}" if pd.notna(r.get("measured_logS")) else "no comparable measured label found"
            cand_rows.append(
                "<tr class='cand-row' "
                f"data-smi='{html.escape(smi.lower())}' "
                f"data-ev='{html.escape(ev)}' "
                f"data-pareto='{str(bool(r.get('is_pareto_supported', False))).lower()}'>"
                f"<td>{img}</td>"
                f"<td><code>{html.escape(smi)}</code></td>"
                f"<td>{r['pred_logS']:.3f} {html.escape(str(r.get('pred_logS_unit', 'log10(mol/L)')))}</td>"
                f"<td>{html.escape(pi_str)}</td>"
                f"<td>{'supported' if r.get('is_supported') else 'not_supported'} ({r.get('applicability_similarity', 0.0):.3f})</td>"
                f"<td><span class='badge {badge_cls}'>{html.escape(ev)}</span></td>"
                f"<td>{html.escape(meas)}</td>"
                f"<td>{'Yes' if r.get('is_pareto_supported') else 'No'}</td>"
                f"<td>{html.escape(str(r.get('caution_flags', '')))}</td>"
                "</tr>"
            )
    else:
        cand_rows.append("<tr><td colspan='9'>Not available — stage not executed.</td></tr>")

    fig_cards = []
    for fname in sorted((run_root / "figures").glob("*.png")) if (run_root / "figures").exists() else []:
        uri = _img_uri(fname)
        if uri:
            fig_cards.append(f"<div class='card'><h4>{html.escape(fname.name)}</h4><img src='{uri}' style='max-width:100%;'/></div>")

    hyp_html = "".join(f"<li><strong>{html.escape(k)}:</strong> {html.escape(str(v))}</li>" for k, v in hyp.items()) or "<li>Not available</li>"

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>MOLGENESIS Phase 3 Evidence Dashboard</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 0; background: #f8fafc; color: #0f172a; }}
  header {{ background: #0f172a; color: #fff; padding: 16px 24px; }}
  nav {{ display: flex; flex-wrap: wrap; gap: 8px; background: #1e293b; padding: 8px 24px; }}
  nav button {{ background: #334155; color: #fff; border: none; padding: 8px 12px; border-radius: 6px; cursor: pointer; }}
  nav button.active {{ background: #2563eb; }}
  main {{ padding: 20px 24px; }}
  .tab {{ display: none; }}
  .tab.active {{ display: block; }}
  .banner {{ background: #fef3c7; border-left: 4px solid #d97706; padding: 12px 16px; margin-bottom: 16px; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 16px; margin-bottom: 16px; overflow-x: auto; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
  th, td {{ border: 1px solid #e2e8f0; padding: 8px; text-align: left; }}
  th {{ background: #f1f5f9; }}
  .badge {{ padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }}
  .badge-hyp {{ background: #e0e7ff; color: #1e40af; }}
  .badge-ext {{ background: #dcfce7; color: #166534; }}
  .na {{ color: #64748b; font-style: italic; }}
  code {{ word-break: break-all; }}
</style>
</head>
<body>
<header>
  <h1>MOLGENESIS — Phase 3 Research Verification Dashboard</h1>
  <p>Run Root: {html.escape(str(run_root))}</p>
</header>
<nav>
  <button class="active" onclick="showTab('A', this)">A. Overview</button>
  <button onclick="showTab('B', this)">B. Predictors</button>
  <button onclick="showTab('C', this)">C. Uncertainty</button>
  <button onclick="showTab('D', this)">D. Optimizer</button>
  <button onclick="showTab('E', this)">E. Candidate Explorer</button>
  <button onclick="showTab('F', this)">F. Verification Ledger</button>
  <button onclick="showTab('G', this)">G. Reproducibility</button>
</nav>
<main>
  <div class="banner">
    <strong>Research Only — Computational Hypotheses:</strong> Ranked candidates carry E0–E2 computational/identity status unless E4 independent experimental measurements are verified under matched conditions. No chemical safety or synthesis claims are made.
  </div>

  <section id="A" class="tab active">
    <div class="card"><h2>Prespecified Hypotheses (H3-A to H3-E)</h2><ul>{hyp_html}</ul></div>
    <div class="card"><h2>Shortlist Counts</h2><pre>{html.escape(json.dumps(sl_sum, indent=2))}</pre></div>
    <div class="card"><h2>Phase 2 Snapshot Manifest</h2><pre>{html.escape(json.dumps(snap, indent=2)[:8000])}</pre></div>
  </section>

  <section id="B" class="tab">
    <div class="card"><h2>Reproduced Predictor Metrics</h2>{_safe_table(run_root / 'predictions' / 'paired_model_comparison.csv')}</div>
  </section>

  <section id="C" class="tab">
    <div class="banner">Coverage on optimized generated molecules has NOT been established under exchangeability.</div>
    <div class="card"><h2>Calibration Coverage by Group</h2>{_safe_table(run_root / 'calibration' / 'coverage_by_group.csv')}</div>
    <div class="card"><h2>Selective Risk-Coverage Curve</h2>{_safe_table(run_root / 'calibration' / 'risk_coverage.csv')}</div>
  </section>

  <section id="D" class="tab">
    <div class="card"><h2>Paired-Seed Search Statistics</h2>{_safe_table(run_root / 'search' / 'paired_seed_statistics.csv')}</div>
    <div class="card"><h2>Hypervolume Reconciliation</h2>{_safe_table(run_root / 'audits' / 'hypervolume_reconciliation.csv')}</div>
  </section>

  <section id="E" class="tab">
    <div class="card">
      <h2>Supported Exploration Shortlist (Top 50)</h2>
      <label>SMILES Filter: <input id="qSmi" oninput="filterTbl()"/></label>
      <label><input id="qPar" type="checkbox" onchange="filterTbl()"/> Supported-Pareto only</label>
    </div>
    <div class="card">
      <table>
        <thead><tr><th>2D</th><th>SMILES</th><th>Pred logS</th><th>Conformal PI</th><th>Domain</th><th>Evidence</th><th>Measured logS</th><th>Pareto</th><th>Flags</th></tr></thead>
        <tbody>{''.join(cand_rows)}</tbody>
      </table>
    </div>
  </section>

  <section id="F" class="tab">
    <div class="card"><h2>External Reference &amp; Evidence Ledger</h2>{_safe_table(run_root / 'external_evidence' / 'experimental_label_evidence.csv')}</div>
  </section>

  <section id="G" class="tab">
    <div class="card"><h2>Run Registry Index</h2>{_safe_table(run_root / 'manifests' / 'run_registry_index.csv')}</div>
    <div class="card"><h2>Generated Figures</h2>{''.join(fig_cards) if fig_cards else '<p class="na">No figures generated.</p>'}</div>
  </section>
</main>
<script>
function showTab(id, btn) {{
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('nav button').forEach(b => b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
}}
function filterTbl() {{
  const s = document.getElementById('qSmi').value.toLowerCase();
  const p = document.getElementById('qPar').checked;
  document.querySelectorAll('.cand-row').forEach(r => {{
    const okS = !s || r.dataset.smi.includes(s);
    const okP = !p || r.dataset.pareto === 'true';
    r.style.display = (okS && okP) ? '' : 'none';
  }});
}}
</script>
</body>
</html>
"""
    atomic_write_text(output_html, doc)
    return output_html


def main() -> int:
    parser = argparse.ArgumentParser(description="Build offline Phase 3 HTML dashboard.")
    parser.add_argument("--run-root", type=str, required=True, help="Root directory of Phase 3 outputs.")
    parser.add_argument("--output", type=str, required=True, help="Destination HTML file path.")
    args = parser.parse_args()

    logger = configure_logging()
    out = build_dashboard_phase3(Path(args.run_root), Path(args.output))
    logger.info("Phase 3 dashboard exported to %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
