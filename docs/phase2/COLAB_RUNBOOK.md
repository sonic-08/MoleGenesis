# MOLGENESIS Phase 2 Colab Execution Runbook

All implementation lives in standalone `.py` files. Use Colab solely as a runtime launcher.

## 1. Setup (ZIP/Drive or optional GitHub)

### Option A: ZIP in Google Drive (No GitHub required)
```python
from google.colab import drive
drive.mount('/content/drive')
!mkdir -p /content/MOLGENESIS
!unzip -q /content/drive/MyDrive/MOLGENESIS/MOLGENESIS_source.zip -d /content/MOLGENESIS
%cd /content/MOLGENESIS
!python -m pip install -r requirements.txt
!python -m pip install -r requirements-dev.txt
!python -m pip install -e . --no-deps
!python scripts/doctor.py --device auto
!python -m pytest -q
```

### Option B: Optional GitHub Clone
```python
!git clone https://github.com/sonic-08/MoleGenesis.git /content/MOLGENESIS
%cd /content/MOLGENESIS
!python -m pip install -r requirements.txt
!python -m pip install -r requirements-dev.txt
!python -m pip install -e . --no-deps
!python scripts/doctor.py --device auto
!python -m pytest -q
```

## 2. Phase 2 Smoke Run (Verify Plumbing First)
```python
!python scripts/audit_phase2.py --config configs/phase2_smoke.yaml --workdir /content/molgenesis-phase2-smoke
!python scripts/run_phase2.py --config configs/phase2_smoke.yaml --workdir /content/molgenesis-phase2-smoke --device auto
```

## 3. Phase 2 Research Run (T4 GPU Recommended)
```python
!python scripts/run_phase2.py --config configs/phase2_research.yaml --workdir /content/molgenesis-phase2-work --device auto
!python scripts/build_report_phase2.py --config configs/phase2_research.yaml --workdir /content/molgenesis-phase2-work
!python scripts/build_dashboard_phase2.py --config configs/phase2_research.yaml --workdir /content/molgenesis-phase2-work
```

## 4. Resuming & Syncing After Disconnect (if Drive mounted)
```python
!python scripts/sync_artifacts.py --source /content/molgenesis-phase2-work --destination /content/drive/MyDrive/MOLGENESIS_PHASE2
# After disconnect:
!python scripts/sync_artifacts.py --source /content/drive/MyDrive/MOLGENESIS_PHASE2 --destination /content/molgenesis-phase2-work --restore
!python scripts/run_phase2.py --config configs/phase2_research.yaml --workdir /content/molgenesis-phase2-work --device auto --resume
```

## 5. Download Offline Outputs
```python
from google.colab import files
files.download("/content/molgenesis-phase2-work/phase2/dashboard_phase2.html")
files.download("/content/molgenesis-phase2-work/phase2/PHASE2_RESEARCH_REPORT.md")
files.download("/content/molgenesis-phase2-work/phase2/verification/phase2_candidates.csv")
files.download("/content/molgenesis-phase2-work/phase2/search/benchmark_summary_phase2.csv")
```
