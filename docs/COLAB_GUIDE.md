# Google Colab Execution Guide

Hosted Colab uses a notebook UI as a launcher; all MOLGENESIS code lives in standalone `.py` files.

## 1. Setup in Colab

```python
!git clone <YOUR_REPOSITORY_URL> /content/molgenesis
%cd /content/molgenesis
!python -m pip install -r requirements.txt
!python -m pip install -r requirements-dev.txt
!python -m pip install -e . --no-deps
!python scripts/doctor.py
!python -m pytest -q
```

## 2. Run Smoke or Research Pipeline

Keep hot data in `/content/molgenesis-work` (ephemeral local SSD), then sync completed artifacts to Google Drive:

```python
from google.colab import drive
drive.mount('/content/drive')
```

```python
!python scripts/run_pipeline.py --config configs/smoke.yaml --workdir /content/molgenesis-smoke --device auto
!python scripts/sync_artifacts.py --source /content/molgenesis-smoke --destination /content/drive/MyDrive/MOLGENESIS_SMOKE
```

For full research runs:

```python
!python scripts/run_pipeline.py --config configs/research.yaml --workdir /content/molgenesis-work --device auto
!python scripts/sync_artifacts.py --source /content/molgenesis-work --destination /content/drive/MyDrive/MOLGENESIS
```

## 3. Resuming After Runtime Reset

```python
!python scripts/sync_artifacts.py --source /content/drive/MyDrive/MOLGENESIS --destination /content/molgenesis-work --restore
!python scripts/run_pipeline.py --config configs/research.yaml --workdir /content/molgenesis-work --device auto --resume
```
