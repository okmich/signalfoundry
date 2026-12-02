"""The downloader keeps the store on the broker server's clock whatever the tz labels or offset guesses say.

A fake MT5 serves bars whose epochs carry server wall-clock digits, as the real terminal does. Each test runs the real
``MT5MarketDataFetcher.fetch_and_save_data`` against it and reads back what was written.
"""
from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import okmich_quant_mt5.utils.mt5_data_fetcher as fetcher_mod
from okmich_quant_mt5.utils.mt5_data_fetcher import MT5MarketDataFetcher, _merge_dataframes, _validate_post_merge

NOW = pd.Timestamp.now(tz="UTC").tz_localize(None).floor("5min")
RATE_DTYPE = [("time", "<i8"), ("open", "<f8"), ("high", "<f8"), ("low", "<f8"), ("close", "<f8"),
              ("tick_volume", "<u8"), ("spread", "<i4"), ("real_volume", "<u8")]
LOGGER = "okmich_quant_mt5.utils.mt5_data_fetcher"


def server_bars(days: float = 2, seed: int = 0) -> pd.DataFrame:
    """Continuous 5m bars on naive server wall-clock, ending now, with distinct prices."""
    index = pd.date_range(NOW - pd.Timedelta(days=days), NOW, freq="5min", name="date")
    rng = np.random.default_rng(seed)
    close = 1.1 + np.arange(len(index)) * 1e-5 + rng.integers(0, 9, len(index)) * 1e-6
    return pd.DataFrame({"open": close - 1e-5, "high": close + 2e-5, "low": close - 3e-5, "close": close,
                         "tick_volume": rng.integers(1, 500, len(index)).astype(np.int64),
                         "spread": rng.integers(0, 20, len(index)).astype(np.int32)}, index=index)


class FakeMT5:
    TIMEFRAME_M5 = 5

    def __init__(self, bars: dict, maxbars: int = 100_000_000, cap: int | None = None, tick_offsets: dict | None = None):
        self.bars, self.maxbars, self.cap = bars, maxbars, cap
        self.tick_offsets = tick_offsets or {}   # symbol -> (server offset, staleness) for symbol_info_tick
        self.error = (1, "Success")
        self.range_calls, self.tick_calls = [], 0

    def copy_rates_range(self, symbol, timeframe, start, end):
        assert start.tzinfo is not None and end.tzinfo is not None, "MT5 reads a naive datetime as host local time"
        self.range_calls.append((symbol, pd.Timestamp(start).tz_localize(None), end))
        if symbol not in self.bars:
            self.error = (-2, "Terminal: Invalid params")
            return None
        df = self.bars[symbol]
        epochs = df.index.as_unit("s").asi8
        window = df[(epochs >= int(start.timestamp())) & (epochs <= int(end.timestamp()))]
        if self.cap is not None:
            window = window.iloc[-self.cap:]
        rates = np.zeros(len(window), dtype=RATE_DTYPE)
        rates["time"] = window.index.as_unit("s").asi8
        for col in ("open", "high", "low", "close", "tick_volume", "spread"):
            rates[col] = window[col].to_numpy()
        return rates

    def last_error(self):
        return self.error

    def terminal_info(self):
        return SimpleNamespace(maxbars=self.maxbars)

    def symbol_info(self, symbol):
        return SimpleNamespace(visible=True)

    def symbol_select(self, symbol, enable):
        return True

    def symbol_info_tick(self, symbol):
        self.tick_calls += 1
        offset, stale = self.tick_offsets.get(symbol, (timedelta(hours=2), timedelta(0)))
        return SimpleNamespace(time=int(time.time() + (offset - stale).total_seconds()))


@pytest.fixture
def make_fetcher(tmp_path, monkeypatch):
    monkeypatch.setattr(fetcher_mod.time, "sleep", lambda _: None)

    def _make(fake: FakeMT5, symbols=("EURUSD",), write_mode: str = "parquet", start_days: int = 3) -> MT5MarketDataFetcher:
        monkeypatch.setattr(fetcher_mod, "mt5", fake)
        conf = {"TERMINAL_PATH": "terminal.exe", "LOGIN_SERVER": "Test-Server", "LOGIN_ID": 1, "LOGIN_PASSWORD": "pw",
                "root_dest_path": str(tmp_path), "SYMBOLS": ",".join(symbols), "TIMEFRAME": 5, "WRITE_MODE": write_mode,
                "START_DATE": (NOW - pd.Timedelta(days=start_days)).strftime("%Y-%m-%d")}
        return MT5MarketDataFetcher(conf, initialize=False)
    return _make


def store(fetcher: MT5MarketDataFetcher, symbol: str, bars: pd.DataFrame, label) -> pd.DataFrame:
    """Write ``bars`` (naive server clock) as the stored file, labelled ``label`` like a parquet round trip leaves it."""
    stored = bars.copy()
    stored.index = stored.index.tz_localize(label).as_unit("us")
    stored.to_parquet(f"{fetcher.config.destination_path}/{symbol}.parquet", compression="gzip")
    return pd.read_parquet(f"{fetcher.config.destination_path}/{symbol}.parquet")


def written(fetcher: MT5MarketDataFetcher, symbol: str) -> pd.DataFrame:
    return pd.read_parquet(f"{fetcher.config.destination_path}/{symbol}.parquet")


def metadata(fetcher: MT5MarketDataFetcher) -> dict:
    path = f"{fetcher.config.destination_path}/_metadata.json"
    with open(path) as f:
        return json.load(f)


@pytest.mark.parametrize("label", ["+02:00", "+03:00", "UTC", "-13:15"])
@pytest.mark.parametrize("decoded", [timedelta(hours=2), timedelta(hours=3), timedelta(0)])
def test_incremental_run_keeps_server_clock_whatever_the_label(make_fetcher, label, decoded):
    """The file label, the season and any offset a tick would decode never move a bar: no decode happens at all."""
    srv = server_bars()
    fake = FakeMT5({"EURUSD": srv}, tick_offsets={"EURUSD": (decoded, timedelta(0))})
    fetcher = make_fetcher(fake)
    before = store(fetcher, "EURUSD", srv.iloc[:-100], label)
    assert fetcher.fetch_and_save_data() == {"EURUSD": True}
    out = written(fetcher, "EURUSD")
    assert str(out.index.tz) == str(before.index.tz)
    assert (out.index.tz_localize(None) == srv.index).all() and len(out) == len(srv)
    assert (out.to_numpy() == srv.to_numpy()).all()
    assert out.dtypes.equals(before.dtypes) and out.index.unit == before.index.unit and out.index.name == before.index.name
    assert out.iloc[:len(before) - 1].equals(before.iloc[:-1]), "stored closed bars are untouched"
    assert fake.tick_calls == 0
    assert fake.range_calls[0][1] == srv.index[len(before) - 13], "resumes 12 closed bars before the stored last bar"


def test_run_with_nothing_new_rewrites_the_same_bars(make_fetcher):
    srv = server_bars()
    fetcher = make_fetcher(FakeMT5({"EURUSD": srv}))
    before = store(fetcher, "EURUSD", srv, "+02:00")
    assert fetcher.fetch_and_save_data() == {"EURUSD": True}
    assert written(fetcher, "EURUSD").equals(before)


def test_shifted_fetch_is_refused_and_nothing_written(make_fetcher, caplog):
    """The stored bars sit 1 h off the server (a DST or offset slip in an earlier run): the seam check refuses."""
    srv = server_bars()
    fetcher = make_fetcher(FakeMT5({"EURUSD": srv}))
    shifted = srv.iloc[:-100].copy()
    shifted.index = shifted.index + pd.Timedelta(hours=1)
    before = store(fetcher, "EURUSD", shifted, "+02:00")
    with caplog.at_level(logging.ERROR, logger=LOGGER):
        assert fetcher.fetch_and_save_data() == {"EURUSD": False}
    assert written(fetcher, "EURUSD").equals(before)
    assert "differ in price" in caplog.text and "nothing written" in caplog.text


def test_revised_seam_bar_is_refused(make_fetcher, caplog):
    srv = server_bars()
    fetcher = make_fetcher(FakeMT5({"EURUSD": srv}))
    stale = srv.iloc[:-100].copy()
    stale.iloc[-5, stale.columns.get_loc("close")] += 1e-4
    before = store(fetcher, "EURUSD", stale, "+02:00")
    with caplog.at_level(logging.ERROR, logger=LOGGER):
        assert fetcher.fetch_and_save_data() == {"EURUSD": False}
    assert written(fetcher, "EURUSD").equals(before)
    assert "1 of the last 12 stored closed bars differ in price" in caplog.text


def test_stored_bar_the_server_lacks_is_refused(make_fetcher, caplog):
    """A junk tail bar (e.g. a Saturday bar from an earlier bad run) is not on the server."""
    srv = server_bars()
    fetcher = make_fetcher(FakeMT5({"EURUSD": srv}))
    junk = srv.iloc[:-100].copy()
    junk.loc[junk.index[-1] + pd.Timedelta(minutes=2)] = junk.iloc[-1]
    before = store(fetcher, "EURUSD", junk, "+02:00")
    with caplog.at_level(logging.ERROR, logger=LOGGER):
        assert fetcher.fetch_and_save_data() == {"EURUSD": False}
    assert written(fetcher, "EURUSD").equals(before)
    assert "is not on the server" in caplog.text


def test_missing_file_downloads_in_full_and_ignores_metadata(make_fetcher, caplog):
    """A metadata entry without a data file used to resume from it and write a fragment."""
    srv = server_bars()
    fake = FakeMT5({"EURUSD": srv, "GBPUSD": server_bars(seed=1)})
    fetcher = make_fetcher(fake, symbols=("EURUSD",))
    store(fetcher, "GBPUSD", fake.bars["GBPUSD"], "+02:00")
    with open(f"{fetcher.config.destination_path}/_metadata.json", "w") as f:
        json.dump({"EURUSD": {"last_datetime": str(srv.index[-30]), "bars_count": 142564}}, f)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert fetcher.fetch_and_save_data() == {"EURUSD": True}
    out = written(fetcher, "EURUSD")
    assert len(out) == len(srv) and (out.index.tz_localize(None) == srv.index).all()
    assert str(out.index.tz) == str(written(fetcher, "GBPUSD").index.tz)
    assert fake.range_calls[0][1] == pd.Timestamp(fetcher.config.start_date).tz_localize(None)
    assert "ignoring it and downloading in full" in caplog.text
    assert metadata(fetcher)["EURUSD"]["bars_count"] == len(srv)
    assert fake.tick_calls == 0, "the folder's label is used, nothing is decoded"


def test_new_file_takes_the_most_common_folder_label(make_fetcher):
    fake = FakeMT5({s: server_bars(seed=i) for i, s in enumerate(("A", "B", "C", "NEW"))})
    fetcher = make_fetcher(fake, symbols=("NEW",))
    for s, label in (("A", "+02:00"), ("B", "+02:00"), ("C", "+03:00")):
        store(fetcher, s, fake.bars[s], label)
    assert fetcher.fetch_and_save_data() == {"NEW": True}
    assert str(written(fetcher, "NEW").index.tz) == str(written(fetcher, "A").index.tz)


def test_leftover_temporary_and_unreadable_files_do_not_block_a_new_symbol(make_fetcher, caplog):
    """A killed run can leave a 0-byte temporary file: under the downloader's prefix it is skipped, under any other name
    it is unreadable and skipped with a warning."""
    fake = FakeMT5({s: server_bars(seed=i) for i, s in enumerate(("A", "NEW"))})
    fetcher = make_fetcher(fake, symbols=("NEW",))
    store(fetcher, "A", fake.bars["A"], "+03:00")
    dest = fetcher.config.destination_path
    for name in (f"{fetcher_mod._TEMP_PREFIX}x1.parquet", "tmpk2v9q1.parquet"):
        open(os.path.join(dest, name), "wb").close()
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert fetcher.fetch_and_save_data() == {"NEW": True}
    assert str(written(fetcher, "NEW").index.tz) == str(written(fetcher, "A").index.tz)
    assert "tmpk2v9q1.parquet" in caplog.text and fetcher_mod._TEMP_PREFIX not in caplog.text


def test_saves_leave_no_temporary_file(make_fetcher):
    fake = FakeMT5({"EURUSD": server_bars()})
    fetcher = make_fetcher(fake)
    assert fetcher.fetch_and_save_data() == {"EURUSD": True}
    assert sorted(os.listdir(fetcher.config.destination_path)) == ["EURUSD.parquet", "_metadata.json"]


def test_empty_folder_decodes_the_freshest_tick(make_fetcher):
    """The first symbol's tick is stale (market closed); a live one elsewhere in the run gives the offset."""
    fake = FakeMT5({"EURUSD": server_bars(), "BTCUSD": server_bars(seed=1)},
                   tick_offsets={"EURUSD": (timedelta(hours=2), timedelta(hours=40, minutes=7)), "BTCUSD": (timedelta(hours=2), timedelta(0))})
    fetcher = make_fetcher(fake, symbols=("EURUSD", "BTCUSD"))
    assert fetcher.fetch_and_save_data() == {"EURUSD": True, "BTCUSD": True}
    assert written(fetcher, "EURUSD").index.tz.utcoffset(None) == timedelta(hours=2)
    assert str(written(fetcher, "BTCUSD").index.tz) == str(written(fetcher, "EURUSD").index.tz)


def test_empty_folder_with_only_stale_ticks_refuses(make_fetcher, caplog):
    fake = FakeMT5({"EURUSD": server_bars()}, tick_offsets={"EURUSD": (timedelta(hours=2), timedelta(hours=13, minutes=7))})
    fetcher = make_fetcher(fake)
    with caplog.at_level(logging.ERROR, logger=LOGGER):
        assert fetcher.fetch_and_save_data() == {"EURUSD": False}
    assert not os.path.exists(f"{fetcher.config.destination_path}/EURUSD.parquet")
    assert "run while the market is open" in caplog.text


def test_fetch_at_the_terminal_maxbars_is_refused(make_fetcher, caplog):
    fake = FakeMT5({"EURUSD": server_bars()}, maxbars=100, cap=100)
    fetcher = make_fetcher(fake)
    with caplog.at_level(logging.ERROR, logger=LOGGER):
        assert fetcher.fetch_and_save_data() == {"EURUSD": False}
    assert "Max bars in chart" in caplog.text


def test_fetch_cut_at_a_preset_before_restart_is_refused(make_fetcher, caplog):
    """After raising the setting and before a restart, the terminal reports the new maxbars but still cuts at the old one."""
    fake = FakeMT5({"EURUSD": server_bars(days=20)}, maxbars=100_000_000, cap=5000)
    fetcher = make_fetcher(fake, start_days=21)
    with caplog.at_level(logging.ERROR, logger=LOGGER):
        assert fetcher.fetch_and_save_data() == {"EURUSD": False}
    assert "exactly 5000 bars" in caplog.text and "restart the terminal" in caplog.text


def test_a_full_history_that_is_a_multiple_of_5000_but_no_preset_is_kept(make_fetcher):
    """The server's history starts after the requested start and holds exactly 15,000 bars: not a cap."""
    fake = FakeMT5({"EURUSD": server_bars(days=53).iloc[-15_000:]})
    fetcher = make_fetcher(fake, start_days=60)
    assert fetcher.fetch_and_save_data() == {"EURUSD": True}
    assert len(written(fetcher, "EURUSD")) == 15_000


def test_invalid_params_error_carries_the_maxbars_hint(make_fetcher, caplog):
    fetcher = make_fetcher(FakeMT5({}), symbols=("JP225",))
    with caplog.at_level(logging.ERROR, logger=LOGGER):
        assert fetcher.fetch_and_save_data() == {"JP225": False}
    assert "(-2, 'Terminal: Invalid params')" in caplog.text and "Unlimited" in caplog.text


def test_metadata_drift_is_reported_and_the_file_wins(make_fetcher, caplog):
    srv = server_bars()
    fake = FakeMT5({"EURUSD": srv})
    fetcher = make_fetcher(fake)
    before = store(fetcher, "EURUSD", srv.iloc[:-100], "+02:00")
    with open(f"{fetcher.config.destination_path}/_metadata.json", "w") as f:
        json.dump({"EURUSD": {"last_datetime": "2026-11-27 21:50:00-13:15", "bars_count": 5}}, f)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert fetcher.fetch_and_save_data() == {"EURUSD": True}
    assert "disagrees with the data file" in caplog.text
    assert fake.range_calls[0][1] == srv.index[len(before) - 13]
    assert metadata(fetcher)["EURUSD"] | {"last_update": None} == {"last_datetime": str(written(fetcher, "EURUSD").index[-2]), "bars_count": len(srv), "last_update": None}


def test_hdf5_incremental_run_keeps_server_clock(make_fetcher):
    srv = server_bars()
    fetcher = make_fetcher(FakeMT5({"EURUSD": srv}), write_mode="hdf5")
    stored = srv.iloc[:-100].copy()
    stored.index = stored.index.tz_localize("+03:00")
    path = f"{fetcher.config.destination_path}/price_data.h5"
    stored.to_hdf(path, key="EURUSD", mode="w", format="table", data_columns=True)
    assert fetcher.fetch_and_save_data() == {"EURUSD": True}
    out = pd.read_hdf(path, key="EURUSD")
    assert str(out.index.tz) == str(stored.index.tz) and (out.index.tz_localize(None) == srv.index).all()


def test_a_deterministic_post_process_passes_the_next_seam_check(make_fetcher):
    """The stored bars went through post_process; the refetched seam is compared after the same step."""
    srv = server_bars()

    def rounded(df: pd.DataFrame) -> pd.DataFrame:
        return df.assign(**{c: df[c].round(4) for c in ("open", "high", "low", "close")})

    fetcher = make_fetcher(FakeMT5({"EURUSD": srv.iloc[:-100]}))
    assert fetcher.fetch_and_save_data(post_process=rounded) == {"EURUSD": True}
    fetcher = make_fetcher(FakeMT5({"EURUSD": srv}))
    assert fetcher.fetch_and_save_data(post_process=rounded) == {"EURUSD": True}
    assert len(written(fetcher, "EURUSD")) == len(srv)
    assert (written(fetcher, "EURUSD")["close"] == srv["close"].round(4).to_numpy()).all()


def test_parquet_files_are_replaced_atomically(make_fetcher, monkeypatch):
    replaced = []
    real = os.replace

    def spy(src, dst):
        replaced.append((os.path.basename(src), os.path.basename(dst)))
        return real(src, dst)

    monkeypatch.setattr(fetcher_mod.os, "replace", spy)
    monkeypatch.setattr(fetcher_mod.shutil, "move", lambda *a, **k: pytest.fail("shutil.move can copy over the file"))
    fetcher = make_fetcher(FakeMT5({"EURUSD": server_bars()}))
    assert fetcher.fetch_and_save_data() == {"EURUSD": True}
    assert replaced and replaced[0][0].startswith(fetcher_mod._TEMP_PREFIX) and replaced[0][1] == "EURUSD.parquet"


def test_hdf5_symbols_go_into_one_copy_published_at_the_end(make_fetcher, monkeypatch):
    """The live store keeps its old contents until the run's copy replaces it; a failed publish leaves it untouched,
    reports the symbols as failed, writes no metadata and leaves no temporary file."""
    a, b = server_bars(seed=1), server_bars(seed=2)
    fetcher = make_fetcher(FakeMT5({"AAA": a, "BBB": b}), symbols=("AAA", "BBB"), write_mode="hdf5")
    path = f"{fetcher.config.destination_path}/price_data.h5"
    old = a.iloc[:-100].copy()
    old.index = old.index.tz_localize("+02:00")
    old.to_hdf(path, key="AAA", mode="w", format="table", data_columns=True)
    seen_before_publish = {}
    real_publish = fetcher._publish_hdf5

    def publish():
        with pd.HDFStore(path, mode="r") as live:
            seen_before_publish.update(keys=sorted(live.keys()), rows=len(live.select("/AAA")))
        return real_publish()

    monkeypatch.setattr(fetcher, "_publish_hdf5", publish)
    assert fetcher.fetch_and_save_data() == {"AAA": True, "BBB": True}
    assert seen_before_publish == {"keys": ["/AAA"], "rows": len(old)}            # the live store, mid-run
    with pd.HDFStore(path, mode="r") as live:
        assert sorted(live.keys()) == ["/AAA", "/BBB"] and len(live.select("/AAA")) == len(a)
    dest = fetcher.config.destination_path
    assert not [n for n in os.listdir(dest) if n.startswith(fetcher_mod._TEMP_PREFIX)]

    fetcher = make_fetcher(FakeMT5({"AAA": a, "BBB": b, "CCC": server_bars(seed=3)}), symbols=("CCC",),
                           write_mode="hdf5")
    monkeypatch.setattr(fetcher_mod.os, "replace", lambda *args: (_ for _ in ()).throw(OSError("disk full")))
    assert fetcher.fetch_and_save_data() == {"CCC": False}
    with pd.HDFStore(path, mode="r") as live:
        assert sorted(live.keys()) == ["/AAA", "/BBB"]
    assert "CCC" not in metadata(fetcher)
    assert not [n for n in os.listdir(dest) if n.startswith(fetcher_mod._TEMP_PREFIX)]


@pytest.mark.parametrize("n", [20, 200, 2000, 20000])
def test_merge_keeps_the_fetched_version_of_every_overlapping_bar(n):
    """The stored last bar may have been saved while forming; the refetch overlaps it and must win, at any file size."""
    index = pd.date_range("2025-01-06", periods=n, freq="5min")
    stored = pd.DataFrame({"close": 1.0}, index=index)
    newest = pd.DatetimeIndex([index[-1] + pd.Timedelta("5min")])
    fetched = pd.DataFrame({"close": 1.2}, index=index[-13:].append(newest))
    merged = _merge_dataframes(stored, fetched)
    assert merged.index.is_monotonic_increasing and not merged.index.has_duplicates and len(merged) == n + 1
    assert (merged["close"].iloc[-14:] == 1.2).all() and (merged["close"].iloc[:-14] == 1.0).all()


def test_post_merge_rejects_an_index_of_mixed_labels():
    """The old failure itself: bars under two labels concatenate into an object index, which is now refused."""
    a = pd.DataFrame({"close": [1.0]}, index=pd.DatetimeIndex([datetime(2026, 7, 1, 10)]).tz_localize("+02:00"))
    b = pd.DataFrame({"close": [2.0]}, index=pd.DatetimeIndex([datetime(2026, 7, 1, 10)]).tz_localize("+03:00"))
    merged = _merge_dataframes(a, b)
    assert "different tz labels" in _validate_post_merge(merged, a, b, "X")
