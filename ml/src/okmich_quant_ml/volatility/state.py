"""``VolState``: everything one refit learned, saved as ``state.json`` + ``arrays.npz`` (no pickle), schema-versioned.

``save`` writes ``<dir>/<anchor>/`` and keeps earlier anchors, so any past week can be replayed with the state that was
live then.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from okmich_quant_ml.volatility.errors import StateVersionError
from okmich_quant_ml.volatility.forecasters import HarFit, Horizon, SymbolFit
from okmich_quant_ml.volatility.profile import SeasonalProfile

SCHEMA_VERSION = "1.0"
STATE_FILE, ARRAYS_FILE = "state.json", "arrays.npz"


@dataclass(frozen=True)
class VolState:
    anchor: pd.Timestamp
    train_start: pd.Timestamp
    refit_index: int
    config_hash: str
    fits: dict[str, SymbolFit] = field(default_factory=dict)
    code_version: str = ""

    def save(self, directory: Path) -> Path:
        out = Path(directory) / self.anchor.strftime("%Y%m%dT%H%MZ")
        out.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {}
        symbols = {}
        for s, f in self.fits.items():
            arrays.update(f.profile.to_arrays(prefix=f"{s}/profile/"))
            har = {}
            for hz, fit in f.har.items():
                arrays[f"{s}/har/{hz}/beta"] = fit.beta
                har[str(hz)] = {"smear": fit.smear}
            symbols[s] = {"floor_raw": f.floor_raw, "floor_star": f.floor_star, "har": har}
        header = {"schema_version": SCHEMA_VERSION, "code_version": self.code_version,
                  "anchor": self.anchor.isoformat(),
                  "train_start": self.train_start.isoformat(), "refit_index": self.refit_index,
                  "config_hash": self.config_hash, "symbols": symbols}
        np.savez(out / ARRAYS_FILE, **arrays)
        (out / STATE_FILE).write_text(json.dumps(header, indent=1), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: Path) -> "VolState":
        path = Path(path)
        header = json.loads((path / STATE_FILE).read_text(encoding="utf-8"))
        major = header.get("schema_version", "0").split(".")[0]
        if major != SCHEMA_VERSION.split(".")[0]:
            raise StateVersionError(f"state schema {header.get('schema_version')} is not {SCHEMA_VERSION}")
        with np.load(path / ARRAYS_FILE, allow_pickle=False) as npz:
            arrays = {k: npz[k] for k in npz.files}
        fits = {}
        for s, meta in header["symbols"].items():
            profile = SeasonalProfile.from_arrays(arrays, prefix=f"{s}/profile/")
            har = {Horizon(hz): HarFit(arrays[f"{s}/har/{hz}/beta"], float(m["smear"]))
                   for hz, m in meta["har"].items()}
            fits[s] = SymbolFit(s, profile, float(meta["floor_raw"]), float(meta["floor_star"]), har)
        return cls(pd.Timestamp(header["anchor"]), pd.Timestamp(header["train_start"]), int(header["refit_index"]),
                   header["config_hash"], fits, header.get("code_version", ""))
