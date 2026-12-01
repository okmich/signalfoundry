"""``VolState``: everything one refit learned, saved as ``state.json`` + ``arrays.npz`` (no pickle), schema-versioned.

``save`` writes ``<dir>/<anchor>/`` and keeps earlier anchors, so any past week can be replayed with the state that was
live then. A snapshot is written into a hidden temporary folder and renamed into place once both files are on disk, so
a reader sees a complete snapshot or none. A re-save of an anchor publishes a new version beside the existing one
(``<anchor>.1``, ``<anchor>.2``, ...) and only then removes the superseded one, so the anchor stays loadable at every
moment; readers take the newest complete version of each anchor. An interrupted save leaves every earlier snapshot
loadable.

``skipped`` names each configured symbol the refit could not fit and why (no panel, under 4 weeks of training bars,
flat prices); the other symbols' fits are unaffected.
"""
from __future__ import annotations

import json
import os
import shutil
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd

from okmich_quant_ml.volatility.errors import StateVersionError
from okmich_quant_ml.volatility.forecasters import HarFit, Horizon, SymbolFit
from okmich_quant_ml.volatility.instruments import Instrument
from okmich_quant_ml.volatility.profile import SeasonalProfile

SCHEMA_VERSION = "1.1"
STATE_FILE, ARRAYS_FILE = "state.json", "arrays.npz"
SNAPSHOT_FORMAT = "%Y%m%dT%H%MZ"


@dataclass(frozen=True)
class VolState:
    anchor: pd.Timestamp
    train_start: pd.Timestamp
    refit_index: int
    config_hash: str
    fits: Mapping[str, SymbolFit] = field(default_factory=dict)
    code_version: str = ""
    skipped: Mapping[str, str] = field(default_factory=dict)       # symbol -> why the refit holds no fit for it

    def __post_init__(self) -> None:
        object.__setattr__(self, "fits", MappingProxyType(dict(self.fits)))
        object.__setattr__(self, "skipped", MappingProxyType(dict(self.skipped)))

    def save(self, directory: Path) -> Path:
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        name = self.anchor.tz_convert("UTC").strftime(SNAPSHOT_FORMAT)
        arrays: dict[str, np.ndarray] = {}
        symbols = {}
        for s, f in self.fits.items():
            arrays.update(f.profile.to_arrays(prefix=f"{s}/profile/"))
            har = {}
            for hz, fit in f.har.items():
                arrays[f"{s}/har/{hz}/beta"] = fit.beta
                har[str(hz)] = {"smear": fit.smear}
            symbols[s] = {"instrument": f.instrument.to_record(), "floor_raw": f.floor_raw,
                          "floor_star": f.floor_star, "har": har}
        header = {"schema_version": SCHEMA_VERSION, "code_version": self.code_version,
                  "anchor": self.anchor.isoformat(), "train_start": self.train_start.isoformat(),
                  "refit_index": self.refit_index, "config_hash": self.config_hash, "symbols": symbols,
                  "skipped": dict(self.skipped)}
        existing = [p for p in root.iterdir() if p.is_dir() and _snapshot_key(p.name, name) is not None]
        version = 1 + max(_snapshot_key(p.name, name) for p in existing) if existing else 0
        tmp = root / f".{name}.{uuid.uuid4().hex}.tmp"
        tmp.mkdir()
        with open(tmp / ARRAYS_FILE, "wb") as fh:
            np.savez(fh, **arrays)
            fh.flush()
            os.fsync(fh.fileno())
        with open(tmp / STATE_FILE, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(header, indent=1))
            fh.flush()
            os.fsync(fh.fileno())
        final = root / (name if version == 0 else f"{name}.{version}")
        tmp.rename(final)                        # the publish: atomic, and earlier versions are still in place
        for old in existing:                     # superseded versions of this anchor; a leftover is never read
            shutil.rmtree(old, ignore_errors=True)
        return final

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
            fits[s] = SymbolFit(s, Instrument.from_record(meta["instrument"]), profile, float(meta["floor_raw"]),
                                float(meta["floor_star"]), har)
        return cls(pd.Timestamp(header["anchor"]), pd.Timestamp(header["train_start"]), int(header["refit_index"]),
                   header["config_hash"], fits, header.get("code_version", ""), header.get("skipped", {}))


def _snapshot_key(folder: str, anchor: str | None = None) -> int | None:
    """The version of a snapshot folder name (``<anchor>`` is 0, ``<anchor>.<n>`` is n), or None when the name is not
    a snapshot (of ``anchor``, when given)."""
    base, _, version = folder.partition(".")
    if folder.startswith(".") or (version and not version.isdigit()) or (anchor is not None and base != anchor):
        return None
    return int(version or 0)


def saved_states(directory: Path) -> list[Path]:
    """The newest complete snapshot of each anchor under ``directory``, oldest anchor first (temporary, partial and
    superseded folders are skipped)."""
    root = Path(directory)
    if not root.is_dir():
        return []
    newest: dict[str, tuple[int, Path]] = {}
    for p in root.iterdir():
        version = _snapshot_key(p.name)
        if version is None or not (p.is_dir() and (p / STATE_FILE).is_file() and (p / ARRAYS_FILE).is_file()):
            continue
        anchor = p.name.partition(".")[0]
        if anchor not in newest or version > newest[anchor][0]:
            newest[anchor] = (version, p)
    return [newest[a][1] for a in sorted(newest)]
