"""``VolState``: everything one refit learned, saved as ``state.json`` + ``arrays.npz`` (no pickle), schema-versioned.

A state holds, per configured symbol, the instrument, profile, floors and F1; for the ridge models, each symbol's
fit-side preprocessing (profile and floor fitted on the bars before the ridge cutoff), the fit-side profile of every
factor-basket symbol the cross-asset input reads, and F3 per symbol and F2 (pooled) with their smears; the calendar
coverage end it was fitted with; and for the books, each symbol's span model on the gap panel, the pooled span ridge per cadence, the
basket's gap profiles and the book targets σ*² (measured once, carried by later states). ``skipped`` names each
configured symbol the refit could not fit and why (no panel, under 4 weeks of training bars, flat prices),
``ridge_skipped`` each ridge model it could not fit and ``book_skipped`` each book; the other fits are unaffected.

``save`` writes ``<dir>/<anchor>/`` and keeps earlier anchors, so any past week can be replayed with the state that was
live then. A snapshot is written into a hidden temporary folder and renamed into place once both files are on disk, so
a reader sees a complete snapshot or none. A re-save of an anchor publishes a new version beside the existing one
(``<anchor>.1``, ``<anchor>.2``, ...) and only then removes the superseded one, so the anchor stays loadable at every
moment; readers take the newest complete version of each anchor. An interrupted save leaves every earlier snapshot
loadable.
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

from okmich_quant_ml.volatility.books import BookTargets, Cadence, SpanFit
from okmich_quant_ml.volatility.errors import StateVersionError
from okmich_quant_ml.volatility.forecasters import HarFit, Horizon, RidgeModel, RidgePrep, SymbolFit
from okmich_quant_ml.volatility.instruments import Instrument
from okmich_quant_ml.volatility.profile import SeasonalProfile

SCHEMA_VERSION = "2.0"
STATE_FILE, ARRAYS_FILE = "state.json", "arrays.npz"
SNAPSHOT_FORMAT = "%Y%m%dT%H%MZ"
RIDGE_ARRAYS = ("x_mean", "x_scale", "y_mean", "y_scale", "coef", "intercept", "alpha")
POOLED = "pooled"                    # the key of the pooled model in ``ridge_skipped``


@dataclass(frozen=True)
class VolState:
    anchor: pd.Timestamp
    train_start: pd.Timestamp
    refit_index: int                                               # position of the anchor on the refit grid
    config_hash: str
    fits: Mapping[str, SymbolFit] = field(default_factory=dict)
    code_version: str = ""
    skipped: Mapping[str, str] = field(default_factory=dict)       # symbol -> why the refit holds no fit for it
    basket_profiles: Mapping[str, SeasonalProfile] = field(default_factory=dict)
    own: Mapping[str, RidgeModel] = field(default_factory=dict)    # F3 per symbol
    pooled: RidgeModel | None = None                               # F2
    ridge_skipped: Mapping[str, str] = field(default_factory=dict)  # symbol (F3) or POOLED -> why
    coverage_end: pd.Timestamp | None = None                       # the release calendar's, at the refit
    span: Mapping[str, SpanFit] = field(default_factory=dict)      # the books' span models, per symbol
    span_ridge: Mapping[Cadence, RidgeModel] = field(default_factory=dict)   # the pooled span ridge (V3)
    span_basket: Mapping[str, SeasonalProfile] = field(default_factory=dict)  # basket gap profiles (V3's B3)
    targets: Mapping[str, BookTargets] = field(default_factory=dict)          # σ*² per symbol
    book_skipped: Mapping[str, str] = field(default_factory=dict)  # symbol -> why it has no span model
    ridge_prep: Mapping[str, RidgePrep] = field(default_factory=dict)        # the ridge's preprocessing, per symbol

    def __post_init__(self) -> None:
        for name in ("fits", "skipped", "basket_profiles", "own", "ridge_skipped", "span", "span_ridge",
                     "span_basket", "targets", "book_skipped", "ridge_prep"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))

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
        for b, profile in self.basket_profiles.items():
            arrays.update(profile.to_arrays(prefix=f"basket/{b}/"))
        ridge = {"own": {s: _ridge_to(m, f"ridge/own/{s}/", arrays) for s, m in self.own.items()},
                 POOLED: None if self.pooled is None else _ridge_to(self.pooled, "ridge/pooled/", arrays)}
        span = {}
        for s, f in self.span.items():
            arrays.update(f.profile.to_arrays(prefix=f"span/{s}/profile/"))
            for c, h in f.har.items():
                arrays[f"span/{s}/har/{c}/beta"] = h.beta
            span[s] = {"floor_star": f.floor_star, "har": {str(c): {"smear": h.smear} for c, h in f.har.items()}}
        for b, profile in self.span_basket.items():
            arrays.update(profile.to_arrays(prefix=f"span_basket/{b}/"))
        for sym, prep in self.ridge_prep.items():
            arrays.update(prep.profile.to_arrays(prefix=f"ridge_prep/{sym}/"))
        books = {"span": span, "span_ridge": {str(c): _ridge_to(m, f"span_ridge/{c}/", arrays)
                                              for c, m in self.span_ridge.items()},
                 "span_basket": list(self.span_basket),
                 "targets": {s: {"variance": {str(c): v for c, v in t.variance.items()},
                                 "measured_at": None if t.measured_at is None else t.measured_at.isoformat()}
                             for s, t in self.targets.items()},
                 "skipped": dict(self.book_skipped)}
        header = {"schema_version": SCHEMA_VERSION, "code_version": self.code_version,
                  "anchor": self.anchor.isoformat(), "train_start": self.train_start.isoformat(),
                  "refit_index": self.refit_index, "config_hash": self.config_hash, "symbols": symbols,
                  "skipped": dict(self.skipped), "basket": list(self.basket_profiles), "ridge": ridge,
                  "ridge_skipped": dict(self.ridge_skipped),
                  "coverage_end": None if self.coverage_end is None else self.coverage_end.isoformat(),
                  "books": books, "ridge_prep": {sym: prep.floor_star for sym, prep in self.ridge_prep.items()}}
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
        basket = {b: SeasonalProfile.from_arrays(arrays, prefix=f"basket/{b}/") for b in header.get("basket", [])}
        ridge = header.get("ridge", {"own": {}, POOLED: None})
        own = {s: _ridge_from(meta, f"ridge/own/{s}/", arrays) for s, meta in ridge["own"].items()}
        pooled = None if ridge[POOLED] is None else _ridge_from(ridge[POOLED], "ridge/pooled/", arrays)
        end = header.get("coverage_end")
        books = header.get("books", {})
        span = {s: SpanFit(s, SeasonalProfile.from_arrays(arrays, prefix=f"span/{s}/profile/"), float(m["floor_star"]),
                           {Cadence(c): HarFit(arrays[f"span/{s}/har/{c}/beta"], float(h["smear"]))
                            for c, h in m["har"].items()})
                for s, m in books.get("span", {}).items()}
        span_ridge = {Cadence(c): _ridge_from(m, f"span_ridge/{c}/", arrays)
                      for c, m in books.get("span_ridge", {}).items()}
        span_basket = {b: SeasonalProfile.from_arrays(arrays, prefix=f"span_basket/{b}/")
                       for b in books.get("span_basket", [])}
        targets = {s: BookTargets(t["variance"], None if t["measured_at"] is None else pd.Timestamp(t["measured_at"]))
                   for s, t in books.get("targets", {}).items()}
        prep = {s: RidgePrep(SeasonalProfile.from_arrays(arrays, prefix=f"ridge_prep/{s}/"), float(floor))
                for s, floor in header.get("ridge_prep", {}).items()}
        return cls(pd.Timestamp(header["anchor"]), pd.Timestamp(header["train_start"]), int(header["refit_index"]),
                   header["config_hash"], fits, header.get("code_version", ""), header.get("skipped", {}), basket, own,
                   pooled, header.get("ridge_skipped", {}), None if end is None else pd.Timestamp(end), span,
                   span_ridge, span_basket, targets, books.get("skipped", {}), prep)


def _ridge_to(model: RidgeModel, prefix: str, arrays: dict[str, np.ndarray]) -> dict:
    for name in RIDGE_ARRAYS:
        arrays[f"{prefix}{name}"] = getattr(model, name)
    for s, smear in model.smear.items():
        arrays[f"{prefix}smear/{s}"] = smear
    return {"columns": list(model.columns), "smear": sorted(model.smear)}


def _ridge_from(meta: dict, prefix: str, arrays: dict[str, np.ndarray]) -> RidgeModel:
    return RidgeModel(tuple(meta["columns"]), *(arrays[f"{prefix}{name}"] for name in RIDGE_ARRAYS),
                      smear={s: arrays[f"{prefix}smear/{s}"] for s in meta["smear"]})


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
