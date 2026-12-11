# Phase 3 Google Colab Execution Guide

All MOLGENESIS code lives in standalone `.py` files (zero `.ipynb` files in the repository).

## 1. Setup in Colab

### Option A: Using Google Drive (No GitHub Required)
```python
from google.colab import drive
drive.mount('/content/drive')
```
```bash
%cd /content/drive/MyDrive/MOLGENESIS
!python scripts/phase3/doctor.py --project-root . --output-dir /content/drive/MyDrive/MOLGENESIS_RUNS/doctor
!python -m pytest -q tests/phase3
```

### Option B: Fresh Colab Session with GitHub Clone
```bash
!git clone https://github.com/sonic-08/MoleGenesis.git /content/molgenesis
%cd /content/molgenesis
!python -m pip install -r requirements.txt -r requirements-dev.txt
!python -m pip install -e . --no-deps
!python scripts/phase3/doctor.py --project-root . --output-dir /content/molgenesis-p3/doctor
!python -m pytest -q tests/phase3
```

## 2. Freeze Phase 2 & Audit Exports
```bash
!python scripts/phase3/freeze_phase2.py --project-root . --input-dir /content/molgenesis-p2-work/phase2 --output-dir /content/molgenesis-p3/inputs
!python scripts/phase3/audit_candidates.py --candidates /content/molgenesis-p3/inputs/phase2_snapshot/phase2_candidates.csv --config configs/phase3/standard.yaml --output-dir /content/molgenesis-p3/audits
!python scripts/phase3/audit_objectives.py --candidates /content/molgenesis-p3/inputs/phase2_snapshot/phase2_candidates.csv --objective-config configs/phase3/objectives_v3.yaml --policy configs/phase3/candidate_policy_v3.yaml --output-dir /content/molgenesis-p3/audits
```

## 3. Run End-to-End Phase 3 Pipeline
```bash
!python scripts/phase3/run_phase3.py --config configs/phase3/standard.yaml --phase2-dir /content/molgenesis-p2-work/phase2 --data-dir /content/molgenesis-p2-work --output-dir /content/molgenesis-p3 --device auto --resume
```
Add `--external-lookup` only if you want `lookup_external.py` to query PubChem PUG REST live (offline cache is the default).
