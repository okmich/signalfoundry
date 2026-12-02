"""The seasonal profile: the clock's expected realised variance for each kept hour, fitted on a training window.

Expected RV_t = slot_mean[dst, ny_hour] × weekday_factor[weekday], times week_open_factor on week-open bars. The DST
flag keeps the Tokyo and London opens on the right New York hour; both DST rows are rescaled to one level, so the
profile never steps at a DST change (a 12-month window holds one summer and one winter, and their level gap is regime,
not season).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from okmich_quant_ml.volatility.errors import PanelError

CLIP_Q = 0.995
MIN_SLOT = 20
MIN_WEEK_OPEN = 10
PROFILE_COLUMNS = ("rv", "dst", "ny_hour", "weekday", "week_open")


def _codes(values, n: int) -> tuple[np.ndarray, np.ndarray | None]:
    """(codes, ok): ``values`` as integer codes in [0, n) and which rows hold one, None when all do (a missing,
    fractional or out-of-range value does not; its code is 0, for indexing only). Integer arrays that are all valid
    come back as they are, booleans as 0/1."""
    x = np.asarray(values)
    if x.dtype.kind == "b" and n >= 2:
        return x.astype(np.intp), None
    if x.dtype.kind in "iu":
        if not x.size or (x.min() >= 0 and x.max() < n):
            return x, None
        ok = (x >= 0) & (x < n)
    else:
        if x.dtype.kind != "f":
            x = pd.to_numeric(pd.Series(x), errors="coerce").to_numpy(dtype=np.float64)
        ok = np.isfinite(x) & (x >= 0) & (x < n) & (x == np.floor(x))
        if ok.all():
            return x.astype(np.intp), None
    return np.where(ok, x, 0).astype(np.intp), ok


def clock_fields_read(clock) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """(dst, ny_hour, weekday, week_open, ok) of each row of ``clock`` (a frame or a mapping of arrays) as the profile
    indexes them; ``ok`` marks the rows whose values are all present and in range, None when every row's are."""
    week_open = np.asarray(clock["week_open"])
    if week_open.dtype.kind == "b":
        ok_week = None
    else:
        week_open, ok_week = _codes(week_open, 2)
        week_open = week_open.astype(bool)
    parts = [_codes(clock["dst"], 2), _codes(clock["ny_hour"], 24), _codes(clock["weekday"], 7)]
    oks = [ok for _, ok in parts if ok is not None] + ([ok_week] if ok_week is not None else [])
    ok = np.logical_and.reduce(oks) if oks else None
    return parts[0][0], parts[1][0], parts[2][0], week_open, ok


def frozen_array(values) -> np.ndarray:
    """A read-only float64 copy: a fitted value cannot change after the fit."""
    out = np.array(values, dtype=np.float64, copy=True)
    out.flags.writeable = False
    return out


@dataclass(frozen=True)
class SeasonalProfile:
    slot_mean: np.ndarray            # (2, 24): [dst, ny_hour]
    weekday_factor: np.ndarray       # (7,)
    week_open_factor: float

    def __post_init__(self) -> None:
        slot, weekday = frozen_array(self.slot_mean), frozen_array(self.weekday_factor)
        if slot.shape != (2, 24) or weekday.shape != (7,):
            raise ValueError("a profile is slot_mean (2, 24) and weekday_factor (7,)")
        scales = np.r_[slot.ravel(), weekday, self.week_open_factor]
        if not (np.isfinite(scales).all() and (scales > 0).all()):
            raise PanelError("the seasonal profile has a non-positive or non-finite scale (flat or empty hours)")
        object.__setattr__(self, "slot_mean", slot)
        object.__setattr__(self, "weekday_factor", weekday)
        object.__setattr__(self, "week_open_factor", float(self.week_open_factor))

    @classmethod
    def fit(cls, train: pd.DataFrame, clip_q: float = CLIP_Q, min_count: int = MIN_SLOT) -> "SeasonalProfile":
        """Fit on the training rows only. RV is winsorised at its ``clip_q`` quantile for the fit; week-open bars are
        left out of the slot and weekday fits; a slot or weekday needs ``min_count`` bars."""
        missing = [c for c in PROFILE_COLUMNS if c not in train.columns]
        if missing or len(train) < min_count:
            raise PanelError(f"profile fit needs {PROFILE_COLUMNS} and at least {min_count} rows")
        dst, hour, weekday, week_open, ok = clock_fields_read(train)
        if ok is not None:
            raise PanelError(f"the training rows hold {int((~ok).sum())} missing or out-of-range clock values (dst, "
                             f"ny_hour, weekday, week_open), the first at {train.index[~ok][0]}")
        rv = train["rv"].to_numpy(dtype=np.float64)
        rv = np.minimum(rv, np.quantile(rv, clip_q))
        base = ~week_open
        overall = float(rv[base].mean())
        pooled_total = np.bincount(hour[base], weights=rv[base], minlength=24)
        pooled_count = np.bincount(hour[base], minlength=24)
        pooled = np.where(pooled_count >= min_count, pooled_total / np.maximum(pooled_count, 1), overall)
        slot = np.empty((2, 24))
        for flag in (0, 1):
            sel = base & (dst == flag)
            total = np.bincount(hour[sel], weights=rv[sel], minlength=24)
            count = np.bincount(hour[sel], minlength=24)
            level = float(rv[sel].mean()) if sel.sum() >= min_count else overall
            slot[flag] = np.where(count >= min_count, total / np.maximum(count, 1) * overall / level, pooled)
        slot = np.where(slot > 0, slot, overall)
        ratio = rv / slot[dst, hour]
        w_total = np.bincount(weekday[base], weights=ratio[base], minlength=7)
        w_count = np.bincount(weekday[base], minlength=7)
        weekday_factor = np.where(w_count >= min_count, w_total / np.maximum(w_count, 1), 1.0)
        if week_open.sum() >= MIN_WEEK_OPEN:
            week_open_factor = float(np.mean(ratio[week_open] / weekday_factor[weekday[week_open]]))
        else:
            week_open_factor = 1.0
        return cls(slot, weekday_factor, week_open_factor)

    def expected(self, clock) -> np.ndarray:
        """S_t for each row of ``clock``, a frame or a mapping of arrays with dst, ny_hour, weekday and week_open; NaN
        for a row whose clock values are missing or out of range, so a bad value fails only what reads that row."""
        dst, hour, weekday, week_open, ok = clock_fields_read(clock)
        s = self.slot_mean[dst, hour] * self.weekday_factor[weekday]
        s = np.where(week_open, s * self.week_open_factor, s)
        return s if ok is None else np.where(ok, s, np.nan)

    def to_arrays(self, prefix: str = "") -> dict[str, np.ndarray]:
        return {f"{prefix}slot_mean": self.slot_mean, f"{prefix}weekday_factor": self.weekday_factor,
                f"{prefix}week_open_factor": np.array(self.week_open_factor)}

    @classmethod
    def from_arrays(cls, arrays: dict[str, np.ndarray], prefix: str = "") -> "SeasonalProfile":
        return cls(np.asarray(arrays[f"{prefix}slot_mean"], dtype=np.float64),
                   np.asarray(arrays[f"{prefix}weekday_factor"], dtype=np.float64),
                   float(arrays[f"{prefix}week_open_factor"]))
