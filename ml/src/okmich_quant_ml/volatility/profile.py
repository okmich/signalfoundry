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
        rv = train["rv"].to_numpy(dtype=np.float64)
        rv = np.minimum(rv, np.quantile(rv, clip_q))
        dst = train["dst"].to_numpy().astype(int)
        hour = train["ny_hour"].to_numpy()
        weekday = train["weekday"].to_numpy()
        week_open = train["week_open"].to_numpy(dtype=bool)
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
        """S_t for each row of ``clock``, a frame or a mapping of arrays with dst, ny_hour, weekday and week_open."""
        dst = np.asarray(clock["dst"]).astype(int)
        s = self.slot_mean[dst, np.asarray(clock["ny_hour"])] * self.weekday_factor[np.asarray(clock["weekday"])]
        return np.where(np.asarray(clock["week_open"], dtype=bool), s * self.week_open_factor, s)

    def to_arrays(self, prefix: str = "") -> dict[str, np.ndarray]:
        return {f"{prefix}slot_mean": self.slot_mean, f"{prefix}weekday_factor": self.weekday_factor,
                f"{prefix}week_open_factor": np.array(self.week_open_factor)}

    @classmethod
    def from_arrays(cls, arrays: dict[str, np.ndarray], prefix: str = "") -> "SeasonalProfile":
        return cls(np.asarray(arrays[f"{prefix}slot_mean"], dtype=np.float64),
                   np.asarray(arrays[f"{prefix}weekday_factor"], dtype=np.float64),
                   float(arrays[f"{prefix}week_open_factor"]))
