"""Phase 3-H: Optional PubChem PUG REST structure identity lookup with offline cache."""

from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path
from typing import Any

import requests
from rdkit import Chem

from molgenesis.artifacts import atomic_write_text


class PubChemLookupClient:
    """Rate-limited, retry-capable PubChem PUG REST identity client with JSONL cache."""

    def __init__(
        self,
        cache_path: str | Path,
        base_url: str = "https://pubchem.ncbi.nlm.nih.gov/rest/pug",
        timeout_seconds: int = 15,
        max_retries: int = 3,
        min_interval_seconds: float = 0.35,
        offline: bool = True,
    ) -> None:
        self.cache_path = Path(cache_path)
        self.base_url = base_url.rstrip("/")
        self.timeout = int(timeout_seconds)
        self.max_retries = int(max_retries)
        self.min_interval = float(min_interval_seconds)
        self.offline = bool(offline)
        self._last_req_ts = 0.0
        self.cache: dict[str, dict[str, Any]] = {}
        self._load_cache()

    def _load_cache(self) -> None:
        if not self.cache_path.exists():
            return
        for line in self.cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                self.cache[rec["query_smiles"]] = rec

    def _append_cache(self, rec: dict[str, Any]) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache[rec["query_smiles"]] = rec
        lines = "\n".join(json.dumps(v) for v in self.cache.values()) + "\n"
        atomic_write_text(self.cache_path, lines)

    def lookup_smiles(self, canonical_smiles: str, inchikey: str | None = None) -> dict[str, Any]:
        """Query PubChem CID + properties by SMILES (or return cached/offline result)."""
        if canonical_smiles in self.cache:
            cached = dict(self.cache[canonical_smiles])
            cached["from_cache"] = True
            return cached

        if self.offline:
            return {
                "query_smiles": canonical_smiles,
                "pubchem_identity_status": "OFFLINE_NOT_CACHED",
                "cids": [],
                "matched_inchikey": None,
                "source_date_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "from_cache": False,
            }

        mol = Chem.MolFromSmiles(canonical_smiles)
        if mol is None:
            return {
                "query_smiles": canonical_smiles,
                "pubchem_identity_status": "UNSUPPORTED_QUERY",
                "cids": [],
                "matched_inchikey": None,
                "source_date_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "from_cache": False,
            }
        conn_query = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)

        # Respect rate limit
        dt_wait = self.min_interval - (time.monotonic() - self._last_req_ts)
        if dt_wait > 0:
            time.sleep(dt_wait)

        status = "NETWORK_ERROR"
        cids: list[int] = []
        matched_ik: str | None = None
        url = f"{self.base_url}/compound/smiles/cids/JSON"

        for attempt in range(self.max_retries):
            try:
                self._last_req_ts = time.monotonic()
                resp = requests.post(url, data={"smiles": canonical_smiles}, timeout=self.timeout)
                if resp.status_code == 404:
                    status = "NOT_FOUND_AT_LOOKUP"
                    break
                if resp.status_code in (429, 503):
                    status = "RATE_LIMITED"
                    time.sleep(self.min_interval * (2 ** attempt))
                    continue
                resp.raise_for_status()
                cids = resp.json().get("IdentifierList", {}).get("CID", [])
                if not cids:
                    status = "NOT_FOUND_AT_LOOKUP"
                elif len(cids) > 1:
                    status = "AMBIGUOUS"
                else:
                    # Verify exact InChIKey / stereochemistry via property endpoint
                    prop_url = f"{self.base_url}/compound/cid/{cids[0]}/property/IsomericSMILES,ConnectivitySMILES,InChIKey/JSON"
                    p_resp = requests.get(prop_url, timeout=self.timeout)
                    if p_resp.status_code == 200:
                        props = p_resp.json().get("PropertyTable", {}).get("Properties", [{}])[0]
                        matched_ik = props.get("InChIKey")
                        if inchikey and matched_ik and matched_ik == inchikey:
                            status = "FOUND_EXACT"
                        elif inchikey and matched_ik and matched_ik[:14] == inchikey[:14]:
                            status = "FOUND_CONNECTIVITY_ONLY"
                        else:
                            status = "FOUND_EXACT" if props.get("IsomericSMILES") == canonical_smiles else "FOUND_CONNECTIVITY_ONLY"
                    else:
                        status = "FOUND_CONNECTIVITY_ONLY"
                break
            except requests.RequestException:
                status = "NETWORK_ERROR"
                time.sleep(0.2 * (attempt + 1))

        rec = {
            "query_smiles": canonical_smiles,
            "connectivity_smiles": conn_query,
            "pubchem_identity_status": status,
            "cids": cids,
            "matched_inchikey": matched_ik,
            "source_date_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "from_cache": False,
        }
        self._append_cache(rec)
        return rec
