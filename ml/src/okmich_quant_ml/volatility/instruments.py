"""Instruments: asset class, point size, and the hours and days that are not a market for a symbol.

A non-crypto trading day runs 18:00 → 17:00 New York (``okmich_quant_core.market_session``); the 17:00 roll hour is
never kept. ``masked_slots`` are further
(New York DST flag, New York hour) slots that are not a market for the symbol; they are dropped like the roll hour, and
the symbol's day and week count only its kept hours.
The registry ships with the 25 FXPIG symbols the volatility study
used; callers may pass their own ``Instrument`` objects, so another venue is data, not code.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass

from okmich_quant_core.market_session import ROLL_HOUR as ROLL_HOUR_NY


class AssetClass(enum.StrEnum):
    """The order is part of the pooled model: crypto is the base of the class dummies."""

    CRYPTO = "crypto"
    FX = "fx"
    INDEX = "index"
    METAL = "metal"


@dataclass(frozen=True)
class Instrument:
    name: str
    asset_class: AssetClass
    point: float
    masked_slots: frozenset[tuple[bool, int]] = frozenset()
    closed_days: frozenset[str] = frozenset()          # trading-day dates ("YYYY-MM-DD") dropped as a closed market

    def __post_init__(self) -> None:
        if not isinstance(self.asset_class, AssetClass):
            raise TypeError(f"{self.name}: asset_class must be an AssetClass")
        if not self.point > 0:
            raise ValueError(f"{self.name}: point must be positive")
        per_row = {flag: sum(d == flag for d, _ in self.masked_slots) for flag in (False, True)}
        if per_row[False] != per_row[True]:
            raise ValueError(f"{self.name}: masked hours differ between the DST rows {per_row}")
        if any(h == ROLL_HOUR_NY for _, h in self.masked_slots):
            raise ValueError(f"{self.name}: the roll hour is already dropped")
        if any(not 0 <= h < 24 for _, h in self.masked_slots):
            raise ValueError(f"{self.name}: masked hours must be in 0..23")

    @property
    def is_crypto(self) -> bool:
        return self.asset_class is AssetClass.CRYPTO

    @property
    def bars_per_day(self) -> int:
        return 24 if self.is_crypto else 23 - len(self.masked_slots) // 2

    @property
    def days_per_week(self) -> int:
        return 7 if self.is_crypto else 5

    @property
    def bars_per_week(self) -> int:
        return self.bars_per_day * self.days_per_week

    def to_record(self) -> dict:
        """A JSON-ready record of every field (the config digest and the saved state hold it)."""
        return {"name": self.name, "asset_class": str(self.asset_class), "point": self.point,
                "masked_slots": sorted([bool(d), int(h)] for d, h in self.masked_slots),
                "closed_days": sorted(self.closed_days)}

    @classmethod
    def from_record(cls, record: dict) -> "Instrument":
        return cls(record["name"], AssetClass(record["asset_class"]), float(record["point"]),
                   frozenset((bool(d), int(h)) for d, h in record["masked_slots"]), frozenset(record["closed_days"]))


def _registry() -> dict[str, Instrument]:
    fx5, fx3, idx = 1e-5, 1e-3, 0.01
    rows = [("BTCUSDT", AssetClass.CRYPTO, 0.01), ("ETHUSDT", AssetClass.CRYPTO, 0.01),
            ("EURUSD", AssetClass.FX, fx5), ("USDJPY", AssetClass.FX, fx3), ("AUDCAD", AssetClass.FX, fx5),
            ("US500", AssetClass.INDEX, idx), ("JPN225", AssetClass.INDEX, idx), ("XAUUSD", AssetClass.METAL, 0.01),
            ("USDCAD", AssetClass.FX, fx5), ("EURCHF", AssetClass.FX, fx5), ("HKG50", AssetClass.INDEX, idx),
            ("AUDJPY", AssetClass.FX, fx3), ("AUDUSD", AssetClass.FX, fx5), ("EURCAD", AssetClass.FX, fx5),
            ("EURGBP", AssetClass.FX, fx5), ("EURJPY", AssetClass.FX, fx3), ("GBPCAD", AssetClass.FX, fx5),
            ("GBPJPY", AssetClass.FX, fx3), ("GBPUSD", AssetClass.FX, fx5), ("USDCHF", AssetClass.FX, fx5),
            ("DE30", AssetClass.INDEX, idx), ("DJ30", AssetClass.INDEX, idx), ("RUS2000", AssetClass.INDEX, idx),
            ("USTEC", AssetClass.INDEX, idx), ("XAGUSD", AssetClass.METAL, fx3)]
    return {name: Instrument(name, cls, point) for name, cls, point in rows}


FXPIG_INSTRUMENTS: dict[str, Instrument] = _registry()
FXPIG_POOL: tuple[str, ...] = tuple(FXPIG_INSTRUMENTS)                 # the 25: the pooled fit
FXPIG_BASKET: tuple[str, ...] = FXPIG_POOL[:8]                         # the 8 study symbols: the cross-asset factor


def instrument(name: str, registry: dict[str, Instrument] | None = None) -> Instrument:
    reg = FXPIG_INSTRUMENTS if registry is None else registry
    try:
        return reg[name]
    except KeyError:
        raise KeyError(f"no instrument {name!r} in the registry; pass an Instrument for it") from None
