import enum
import json
import logging
import os
import shutil
import tempfile
import time
from collections import Counter
from datetime import datetime, timedelta, timezone, tzinfo
from typing import Dict, Any, Callable, Optional

import MetaTrader5 as mt5
import numpy as np
import pandas as pd
import pytz

from okmich_quant_mt5.functions import DataFetchError
from okmich_quant_mt5.timeframe_utils import timeframe_minutes_dict
from okmich_quant_utils.data_storage import DataStorage

logger = logging.getLogger(__name__)
standard_tz = pytz.timezone("Etc/UTC")
metadata_filename = "_metadata.json"

# Forex markets trade ~5 days/week, ~23h/day (maintenance breaks vary).
# Crypto trades 24/7. We use a conservative floor for forex so the heuristic
# doesn't reject valid data during holiday-shortened weeks.
_FOREX_TRADING_HOURS_PER_DAY = 20
_CRYPTO_TRADING_HOURS_PER_DAY = 24
_CRYPTO_PREFIXES = ("BTC", "ETH", "LTC", "XRP", "BNB", "SOL", "ADA", "DOGE", "DOT", "AVAX")

# If actual bars are below this fraction of the expected count, the download
# is considered implausible and rejected.
_PLAUSIBILITY_RATIO = 0.15

# Bars are fetched, merged and stored on the broker SERVER's wall clock, which is what MT5 bar times are. The
# downloader never decodes the server's UTC offset: a per-run guess (a stale weekend tick, a DST change between runs)
# would re-express the new bars in the file's label and shift them by the difference, silently.
_BAR_COLUMNS = ["open", "high", "low", "close", "tick_volume", "spread"]
_PRICE_COLUMNS = ["open", "high", "low", "close"]
# An incremental fetch must reproduce this many stored closed bars exactly before anything is written.
_SEAM_BARS = 12
# No broker server clock runs more than 14 h ahead of UTC, so this query end always covers the newest bar.
_QUERY_END_MARGIN = timedelta(hours=14)
# The finite MT5 "Max bars in chart" presets. A terminal whose setting was raised but not yet restarted cuts a fetch at
# the old preset while reporting the new one.
_MAXBARS_PRESETS = frozenset({5_000, 10_000, 50_000, 100_000, 500_000, 1_000_000, 5_000_000, 10_000_000})
# Temporary files the downloader writes into the destination before renaming them into place; never read as data.
_TEMP_PREFIX = ".partial-"
# A live tick's server time sits within this many seconds of a whole quarter-hour offset from the host clock.
_FRESH_TICK_RESIDUAL_S = 60


class WriteMode(enum.StrEnum):
    PARQUET = "parquet"
    HDF5 = "hdf5"


class Config:
    """Holds configuration settings for MT5 data fetching."""

    def __init__(self, config_dict: Dict[str, Any]):
        self.terminal_path = config_dict.get("TERMINAL_PATH")
        self.server = config_dict.get("LOGIN_SERVER")
        self.username = config_dict.get("LOGIN_ID")
        self.password = config_dict.get("LOGIN_PASSWORD")
        self.root_dest_path = config_dict.get("root_dest_path")
        symbols_str = config_dict.get("SYMBOLS", "")
        self.symbols = [s.strip() for s in symbols_str.split(",") if s.strip()] if symbols_str else []

        # Parse start_date to datetime to ensure type consistency
        start_date_str = config_dict.get("START_DATE")
        if isinstance(start_date_str, str):
            self.start_date = datetime.strptime(start_date_str, "%Y-%m-%d").replace(tzinfo=standard_tz)
        elif isinstance(start_date_str, datetime):
            self.start_date = start_date_str if start_date_str.tzinfo else start_date_str.replace(tzinfo=standard_tz)
        else:
            self.start_date = start_date_str  # None or other

        self.timeframe = config_dict.get("TIMEFRAME")

        raw_write_mode = config_dict.get("WRITE_MODE", "parquet")
        try:
            self.write_mode = WriteMode(raw_write_mode)
        except ValueError:
            raise ValueError(f"Invalid WRITE_MODE: '{raw_write_mode}'. Must be one of: {[m.value for m in WriteMode]}")

    def validate(self) -> bool:
        """Validates that required configuration fields are present."""
        required_fields = ["terminal_path", "server", "username", "password", "root_dest_path", "symbols", "start_date", "timeframe"]
        missing = [field for field in required_fields if not getattr(self, field, None)]

        if missing:
            logger.error(f"Missing required configuration fields: {missing}")
            return False

        if not self.symbols:
            logger.error("No symbols specified in configuration")
            return False

        return True

    @property
    def destination_path(self):
        return f"{self.root_dest_path}/{self.server}/{self.timeframe}"


class MetadataHandler:
    """Handles reading and writing metadata to a JSON file."""

    def __init__(self, folder_path: str, file_name: str = "_metadata.json"):
        self.folder_path = folder_path
        self.metadata_filename = file_name

    def read_metadata(self) -> Dict[str, Any]:
        """Reads metadata from the JSON file."""
        json_path = os.path.join(self.folder_path, self.metadata_filename)
        if not os.path.exists(json_path):
            logger.warning(f"Metadata file not found at {json_path}")
            return {}

        try:
            with open(json_path, "r") as f:
                metadata = json.load(f)
            if not isinstance(metadata, dict):
                logger.error(f"Invalid metadata format in {json_path}: Expected a dictionary.")
                return {}
            logger.debug(f"Successfully read metadata from {json_path}")
            return metadata
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse metadata file {json_path}: {e}")
            return {}
        except Exception as e:
            logger.error(f"Error reading metadata file {json_path}: {e}")
            return {}

    def save_metadata(self, metadata_dict: Dict[str, Any]):
        """Saves or updates metadata to the JSON file."""
        json_path = os.path.join(self.folder_path, self.metadata_filename)
        try:
            existing_metadata = self.read_metadata()
            existing_metadata.update(metadata_dict)

            # Write atomically using temp file
            temp_path = json_path + ".tmp"
            with open(temp_path, "w") as f:
                json.dump(existing_metadata, f, indent=4, default=str)
            os.replace(temp_path, json_path)

            logger.debug(f"Saved/updated metadata to {json_path}")
        except Exception as e:
            logger.error(f"Failed to save metadata to {json_path}: {e}")

    def update_symbol_metadata(self, symbol: str, updates: Dict[str, Any]):
        """Update metadata for a single symbol incrementally."""
        metadata = self.read_metadata()
        if symbol not in metadata:
            metadata[symbol] = {}
        metadata[symbol].update(updates)
        self.save_metadata({symbol: metadata[symbol]})


def _estimate_expected_bars(timeframe: int, start_date: datetime, end_date: datetime, symbol: str) -> int:
    """Estimate the plausible number of bars for a date range and timeframe.

    Uses conservative assumptions so that only truly implausible downloads
    (e.g. 12 bars for 2 weeks of H1 data) get rejected.
    """
    bar_minutes = timeframe_minutes_dict.get(timeframe)
    if bar_minutes is None:
        return 0  # unknown timeframe — skip heuristic

    total_minutes = (end_date - start_date).total_seconds() / 60

    is_crypto = any(symbol.upper().startswith(prefix) for prefix in _CRYPTO_PREFIXES)
    if is_crypto:
        trading_fraction = 1.0  # 24/7
    else:
        # Forex: ~5/7 days, ~20/24 hours
        trading_fraction = (5.0 / 7.0) * (_FOREX_TRADING_HOURS_PER_DAY / 24.0)

    available_minutes = total_minutes * trading_fraction
    return int(available_minutes / bar_minutes)


def _validate_download_plausibility(df: pd.DataFrame, timeframe: int, start_date: datetime, end_date: datetime, symbol: str) -> Optional[str]:
    """Check whether the downloaded bar count is plausible.

    Returns None if plausible, or an error message string if not.
    """
    expected = _estimate_expected_bars(timeframe, start_date, end_date, symbol)
    if expected <= 0:
        return None  # can't estimate — pass through

    actual = len(df)
    ratio = actual / expected

    if ratio < _PLAUSIBILITY_RATIO:
        return (
            f"Download for {symbol} looks implausible: got {actual} bars but expected ~{expected} "
            f"(ratio {ratio:.2%}, threshold {_PLAUSIBILITY_RATIO:.0%}). "
            f"Range: {start_date} → {end_date}, timeframe minutes: {timeframe_minutes_dict.get(timeframe)}"
        )
    return None


def _as_mt5_arg(server_time: pd.Timestamp) -> datetime:
    """MT5 query argument for a naive server wall-clock time.

    MetaTrader5 matches a tz-aware datetime by its exact epoch against the bar epochs, which carry server wall-clock
    digits, so the digits go in labelled UTC. A naive datetime would be read as HOST local time instead.
    """
    return pd.Timestamp(server_time).to_pydatetime().replace(tzinfo=timezone.utc)


def _server_clock(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The server wall-clock times of a stored index, whatever tz label the file carries."""
    return index.tz_localize(None) if index.tz is not None else index


def _fetch_server_bars(symbol: str, timeframe: int, start: pd.Timestamp) -> pd.DataFrame:
    """Every bar from ``start`` (naive server wall-clock) to the newest, indexed by naive server wall-clock."""
    end = datetime.now(timezone.utc) + _QUERY_END_MARGIN
    rates = mt5.copy_rates_range(symbol, timeframe, _as_mt5_arg(start), end)
    if rates is None or len(rates) == 0:
        error = mt5.last_error()
        hint = ""
        if error and error[0] == -2:
            hint = (" If the window holds more bars than the terminal's 'Max bars in chart', set it to Unlimited and "
                    "restart the terminal.")
        raise DataFetchError(f"No bars for {symbol} from {start} (server clock): {error}.{hint}")
    df = pd.DataFrame(rates)
    df.index = pd.DatetimeIndex(pd.to_datetime(df["time"], unit="s"), name="date")
    df["tick_volume"] = df["tick_volume"].astype(np.int64)
    return df[_BAR_COLUMNS]


def _check_bar_cap(bars: pd.DataFrame, start: pd.Timestamp, timeframe: int) -> Optional[str]:
    """A fetch cut by the terminal's 'Max bars in chart' returns the newest N bars and no error.

    Refused when the count reaches the terminal's ``maxbars``, or when it equals one of the presets and the first bar
    comes after the requested start: the terminal can return exactly 100,000 bars after the setting is raised and
    before it is restarted, while already reporting the new ``maxbars``. A full history that starts after the
    requested start (the server holds no older bars) passes unless its length is exactly a preset.
    """
    count = len(bars)
    info = mt5.terminal_info()
    maxbars = getattr(info, "maxbars", 0) or 0
    bar = pd.Timedelta(minutes=timeframe_minutes_dict.get(timeframe, 0))
    hint = "set 'Max bars in chart' to Unlimited and restart the terminal"
    if maxbars and count >= maxbars:
        return f"the fetch returned {count} bars, the terminal's 'Max bars in chart' ({maxbars}): {hint}"
    if count in _MAXBARS_PRESETS and bars.index[0] > start + bar:
        return (f"the fetch returned exactly {count} bars, starting at {bars.index[0]} instead of {start}: a terminal bar "
                f"cap, not the start of the server's history. {hint}")
    return None


def _check_seam(stored: pd.DataFrame, fetched: pd.DataFrame) -> Optional[str]:
    """The fetch must reproduce the stored tail before it is merged. Both frames are on naive server wall-clock.

    The last ``_SEAM_BARS`` stored closed bars must come back at the same times with identical prices, and the stored
    last bar (possibly still forming when it was saved) must exist. Anything else means the clock or the data moved
    between runs, and merging would write it into the file.
    """
    seam = stored.iloc[-(_SEAM_BARS + 1):-1]
    if seam.empty:
        return "the stored file has a single bar, so the fetch can't be checked against it; delete it to re-download in full"
    pos = fetched.index.get_indexer(seam.index)
    missing = seam.index[pos < 0]
    if len(missing):
        return f"{len(missing)} of the last {len(seam)} stored closed bars are not on the server (first {missing[0]})"
    differ = (fetched.iloc[pos][_PRICE_COLUMNS].to_numpy() != seam[_PRICE_COLUMNS].to_numpy()).any(axis=1)
    if differ.any():
        t = seam.index[differ][0]
        return (f"{int(differ.sum())} of the last {len(seam)} stored closed bars differ in price from the server (first "
                f"{t}: stored {seam.loc[t, _PRICE_COLUMNS].tolist()}, server {fetched.loc[t, _PRICE_COLUMNS].tolist()})")
    if stored.index[-1] not in fetched.index:
        return f"the stored last bar {stored.index[-1]} is not on the server"
    return None


def _attach_label(bars: pd.DataFrame, label: Optional[tzinfo], like: Optional[pd.DatetimeIndex] = None) -> pd.DataFrame:
    """Label naive server wall-clock bars with ``label`` (digits unchanged), in the unit and name of ``like``."""
    out = bars.copy()
    index = out.index.tz_localize(label) if label is not None else out.index
    if like is not None:
        index = index.as_unit(like.unit).rename(like.name)
    out.index = index
    return out


def _decode_label_from_ticks(symbols: list) -> Optional[timezone]:
    """The server's UTC offset from the freshest tick among ``symbols``, or None when no tick is fresh enough.

    A live tick sits within seconds of a whole quarter-hour offset from the host clock. A stale one (market closed,
    or a quiet symbol) sits anywhere, and would decode a wrong offset.
    """
    ticks = [mt5.symbol_info_tick(s) for s in symbols]
    times = [t.time for t in ticks if t is not None and t.time]
    if not times:
        return None
    lag = max(times) - time.time()
    offset_s = round(lag / 900.0) * 900
    if abs(offset_s) > 14 * 3600 or abs(lag - offset_s) > _FRESH_TICK_RESIDUAL_S:
        return None
    return timezone(timedelta(seconds=offset_s))


def _merge_dataframes(existing_df: pd.DataFrame, new_df: pd.DataFrame) -> pd.DataFrame:
    """Merge existing and new data, keeping the new bar on a duplicate timestamp.

    Duplicates are resolved in append order (new after existing) before sorting, so a stored bar that was still forming
    when it was saved is replaced by its completed version; a sort first would leave the order of equal stamps
    undefined. Deduplication is on the index (timestamp), not row content.
    """
    merged = pd.concat([existing_df, new_df])
    return merged[~merged.index.duplicated(keep="last")].sort_index()


def _validate_post_merge(merged_df: pd.DataFrame, existing_df: Optional[pd.DataFrame], new_df: pd.DataFrame, symbol: str) -> Optional[str]:
    """Validate that the merged result is a proper superset of old + new, minus duplicates.

    Returns None if valid, or an error message string if not.
    """
    if not isinstance(merged_df.index, pd.DatetimeIndex):
        return (f"Post-merge validation failed for {symbol}: the merged index is {merged_df.index.dtype}, not a single "
                f"datetime index (the stored and new bars carry different tz labels)")

    if merged_df.index.duplicated().any():
        dup_count = merged_df.index.duplicated().sum()
        return f"Post-merge validation failed for {symbol}: {dup_count} duplicate timestamps remain"

    if existing_df is not None:
        if len(merged_df) < len(existing_df):
            return (
                f"Post-merge validation failed for {symbol}: merged has {len(merged_df)} rows "
                f"but existing had {len(existing_df)} — data was lost"
            )

    if len(merged_df) < len(new_df):
        return (
            f"Post-merge validation failed for {symbol}: merged has {len(merged_df)} rows "
            f"but new data had {len(new_df)} — data was lost"
        )

    return None


class MT5MarketDataFetcher:
    """Main class to orchestrate MT5 market data fetching and storage."""

    def __init__(self, conf: Dict[str, Any], initialize: bool = True):
        self.config = Config(conf)
        os.makedirs(self.config.destination_path, exist_ok=True)
        self.metadata_handler = MetadataHandler(self.config.destination_path)
        self.data_storage = DataStorage(self.config.destination_path)
        self._new_file_label: Optional[tuple] = None  # (label,) once resolved for the run
        self._hdf5_work: Optional[str] = None           # the run's copy of the HDF5 store, published at the end
        if initialize:
            self.initialize_mt5()

    def initialize_mt5(self):
        """Initializes MetaTrader5 connection."""
        if not mt5.initialize(path=self.config.terminal_path, server=self.config.server, login=self.config.username, password=self.config.password):
            raise Exception(f"Failed to initialize MT5. Error Code: {mt5.last_error()}")
        logger.info(f"MT5 initialized successfully for {self.config.server}")

    def reconfigure(self, conf: Dict[str, Any]) -> None:
        """Reconfigure the fetcher for a new timeframe/symbol set without re-initializing MT5."""
        self.config = Config(conf)
        os.makedirs(self.config.destination_path, exist_ok=True)
        self.metadata_handler = MetadataHandler(self.config.destination_path)
        self.data_storage = DataStorage(self.config.destination_path)
        self._new_file_label: Optional[tuple] = None  # (label,) once resolved for the run

    def shutdown_mt5(self):
        """Shuts down MetaTrader5 connection."""
        mt5.shutdown()
        logger.info("MT5 connection closed")

    def validate_symbol(self, symbol: str) -> bool:
        """Check if symbol is available on the MT5 server."""
        symbol_info = mt5.symbol_info(symbol)
        if symbol_info is None:
            logger.error(f"Symbol '{symbol}' not found on server. Available symbols can be checked in MT5 terminal.")
            return False

        if not symbol_info.visible:
            logger.warning(f"Symbol '{symbol}' exists but is not visible. Attempting to select...")
            if not mt5.symbol_select(symbol, True):
                logger.error(f"Failed to select symbol '{symbol}'")
                return False

        return True

    def validate_data(self, df: pd.DataFrame, symbol: str) -> bool:
        """Validate fetched data for basic integrity issues."""
        if df is None or df.empty:
            logger.warning(f"No data received for {symbol}")
            return False

        if df.isnull().any().any():
            nan_cols = df.columns[df.isnull().any()].tolist()
            logger.warning(f"Data for {symbol} contains NaN values in columns: {nan_cols}")

        if df.index.duplicated().any():
            dup_count = df.index.duplicated().sum()
            logger.warning(f"Data for {symbol} contains {dup_count} duplicate timestamps")

        if len(df) < 1:
            logger.error(f"Data for {symbol} has insufficient rows: {len(df)}")
            return False

        logger.info(f"Data validation passed for {symbol}: {len(df)} bars")
        return True

    def _save_merged_atomically(self, merged_df: pd.DataFrame, symbol: str) -> None:
        """Write merged data to a temp file, then atomically replace the final file."""
        final_path = os.path.join(self.config.destination_path, f"{symbol}.parquet")
        temp_fd, temp_path = tempfile.mkstemp(prefix=_TEMP_PREFIX, suffix=".parquet", dir=self.config.destination_path)
        try:
            os.close(temp_fd)
            merged_df.to_parquet(temp_path, compression="gzip")
            os.replace(temp_path, final_path)                 # atomic on one volume, Windows included
            logger.info(f"Atomically saved {len(merged_df)} bars for {symbol} at {final_path}")
        except Exception:
            if os.path.exists(temp_path):
                os.unlink(temp_path)
            raise

    def _save_merged_hdf5(self, merged_df: pd.DataFrame, symbol: str) -> None:
        """Write the symbol into the run's working copy of the HDF5 store and verify it; the live store is untouched
        until ``_publish_hdf5`` replaces it at the end of the run (one copy per run, not per symbol)."""
        hdf5_path = os.path.join(self.config.destination_path, "price_data.h5")
        if self._hdf5_work is None:
            temp_fd, temp_path = tempfile.mkstemp(prefix=_TEMP_PREFIX, suffix=".h5", dir=self.config.destination_path)
            os.close(temp_fd)
            if os.path.exists(hdf5_path):
                shutil.copy2(hdf5_path, temp_path)
            else:
                os.unlink(temp_path)                          # HDF5 creates the file on the first write
            self._hdf5_work = temp_path
        merged_df.to_hdf(self._hdf5_work, key=symbol, mode="a", format="table", data_columns=True)
        verify_df = pd.read_hdf(self._hdf5_work, key=symbol)
        if len(verify_df) != len(merged_df):
            raise IOError(f"HDF5 verification failed for {symbol}: wrote {len(merged_df)} rows but read back "
                          f"{len(verify_df)}")
        logger.info(f"Wrote {len(merged_df)} bars for {symbol} into the run's copy of {hdf5_path}")

    def _publish_hdf5(self) -> bool:
        """Replace the live HDF5 store with the run's copy (atomic); False, with the copy removed, when it fails."""
        if self._hdf5_work is None:
            return True
        work, self._hdf5_work = self._hdf5_work, None
        try:
            os.replace(work, os.path.join(self.config.destination_path, "price_data.h5"))
            return True
        except OSError as exc:
            logger.error(f"Could not publish the HDF5 store: {exc}; the live store is unchanged")
            if os.path.exists(work):
                os.unlink(work)
            return False

    def _load_existing_data(self, symbol: str) -> Optional[pd.DataFrame]:
        """Load existing data file for a symbol, if it exists."""
        if self.config.write_mode == WriteMode.PARQUET:
            file_path = os.path.join(self.config.destination_path, f"{symbol}.parquet")
            if os.path.exists(file_path):
                return pd.read_parquet(file_path)
        elif self.config.write_mode == WriteMode.HDF5:
            hdf5_path = self._hdf5_work or os.path.join(self.config.destination_path, "price_data.h5")
            if os.path.exists(hdf5_path):
                try:
                    return pd.read_hdf(hdf5_path, key=symbol)
                except KeyError:
                    return None
        return None

    def _folder_labels(self) -> list:
        """The tz label of every data file already in the destination (None for a naive index).

        The downloader's own temporary files are skipped, and so is a file that cannot be read (a temporary file a
        killed run left behind under an older name, for one), with a warning.
        """
        labels = []
        if self.config.write_mode == WriteMode.PARQUET:
            for name in sorted(os.listdir(self.config.destination_path)):
                if not name.endswith(".parquet") or name.startswith(_TEMP_PREFIX):
                    continue
                try:
                    labels.append(pd.read_parquet(os.path.join(self.config.destination_path, name), columns=[]).index.tz)
                except Exception as exc:
                    logger.warning(f"Skipping {name} when reading the destination's tz labels: it cannot be read ({exc})")
        elif self.config.write_mode == WriteMode.HDF5:
            hdf5_path = os.path.join(self.config.destination_path, "price_data.h5")
            if os.path.exists(hdf5_path):
                with pd.HDFStore(hdf5_path, mode="r") as store:
                    labels = [store.select(key, stop=1).index.tz for key in store.keys()]
        return labels

    def _label_for_new_file(self) -> Optional[tzinfo]:
        """The tz label a symbol's first file gets, resolved once per run.

        The label the destination's files already carry (the most common one), so a folder stays on one label.
        For an empty destination, the server offset decoded from the freshest tick among this run's symbols. Raises
        DataFetchError when neither exists: no symbol had a live tick to decode it from.
        """
        if self._new_file_label is not None:
            return self._new_file_label[0]
        labels = self._folder_labels()
        if labels:
            by_name = {str(tz): tz for tz in labels}
            label = by_name[Counter(str(tz) for tz in labels).most_common(1)[0][0]]
            logger.info(f"New files take the destination's tz label {label}")
        else:
            label = _decode_label_from_ticks(self.config.symbols)
            if label is None:
                raise DataFetchError("The destination has no data file to take a tz label from, and no symbol has a live "
                                     "tick to decode the server's offset from: run while the market is open")
            logger.info(f"New files take the server offset decoded from the freshest tick: {label}")
        self._new_file_label = (label,)
        return label

    @staticmethod
    def _warn_on_metadata_drift(symbol: str, sym_metadata: Dict[str, Any], existing_df: pd.DataFrame) -> None:
        """The data file decides where a fetch resumes. A metadata entry that disagrees with it is reported, not used."""
        if not sym_metadata:
            return
        last_closed = existing_df.index[-2] if len(existing_df) >= 2 else existing_df.index[-1]
        recorded, bars = sym_metadata.get("last_datetime"), sym_metadata.get("bars_count")
        if str(recorded) != str(last_closed) or bars != len(existing_df):
            logger.warning(f"{symbol}: _metadata.json (last_datetime {recorded}, {bars} bars) disagrees with the data file "
                           f"(last closed bar {last_closed}, {len(existing_df)} bars); resuming from the file")

    def fetch_and_save_data(self, post_process: Callable[[pd.DataFrame], pd.DataFrame] = None) -> Dict[str, bool]:
        """Fetches and saves market data for all configured symbols.

        Bars are fetched, checked, merged and stored on the broker server's wall clock (MT5 bar times); the server's
        UTC offset is never decoded for an existing file. Pipeline per symbol:
        1. Resume point from the data file itself: its last ``_SEAM_BARS`` closed bars are fetched again. With no data
           file, a full download from the configured start (any metadata entry is ignored).
        2. Fetch from there to the newest bar, then basic data validation.
        3. Guards, any of which refuses the symbol with nothing written:
           - a fetch cut by the terminal's 'Max bars in chart';
           - full download: the bar-count plausibility check;
           - incremental: the seam check, i.e. the refetched stored bars must come back at the same times with
             identical prices, compared after ``post_process`` (the stored bars went through it when saved; it must be
             deterministic and keep the rows).
        4. Label the new bars with the file's own tz label (digits unchanged), then merge (keep latest on duplicates).
        5. Post-merge validation (one datetime index, no data loss, no duplicates)
        6. Atomic write: Parquet, a temporary file renamed over the symbol's file; HDF5, every symbol into one copy of
           the store per run, which replaces the live store at the end of the run.
        7. Update metadata only after successful persist (HDF5: after the run's store is published)
        """
        if not self.config.validate():
            raise ValueError("Invalid configuration: Missing required fields.")

        os.makedirs(self.config.destination_path, exist_ok=True)
        metadata = self.metadata_handler.read_metadata()
        results = {}
        pending_metadata: Dict[str, Dict[str, Any]] = {}
        self._new_file_label = None
        self._hdf5_work = None

        logger.info("Warming up MT5 for 10 seconds before ingestion")
        print("MT5 warmup: ", end="", flush=True)
        for _ in range(10):
            time.sleep(1)
            print(".", end="", flush=True)
        print()

        for symbol in self.config.symbols:
            sym_metadata = metadata.get(symbol, {})
            try:
                if not self.validate_symbol(symbol):
                    logger.error(f"Symbol validation failed for {symbol}")
                    results[symbol] = False
                    continue

                existing_df = self._load_existing_data(symbol)
                if existing_df is not None and existing_df.empty:
                    logger.warning(f"{symbol}: the stored data is empty; downloading in full")
                    existing_df = None
                if existing_df is None:
                    if sym_metadata:
                        logger.warning(f"{symbol}: _metadata.json has an entry but there is no data file; ignoring it and "
                                       f"downloading in full")
                    stored = None
                    start = pd.Timestamp(self.config.start_date).tz_localize(None)
                    label = self._label_for_new_file()
                else:
                    self._warn_on_metadata_drift(symbol, sym_metadata, existing_df)
                    stored = existing_df.set_axis(_server_clock(existing_df.index))
                    start = stored.index[max(0, len(stored) - _SEAM_BARS - 1)]
                    label = existing_df.index.tz

                logger.info(f"Fetching {symbol} from {start} (server clock) to the newest bar")
                fetched = _fetch_server_bars(symbol, self.config.timeframe, start)

                if not self.validate_data(fetched, symbol):
                    logger.error(f"Data validation failed for {symbol}")
                    results[symbol] = False
                    continue

                df = _attach_label(fetched, label, like=existing_df.index if existing_df is not None else None)
                if post_process:
                    df = post_process(df)

                guard_error = _check_bar_cap(fetched, start, self.config.timeframe)
                if guard_error is None and stored is None:
                    now = pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None))
                    guard_error = _validate_download_plausibility(fetched, self.config.timeframe, start, now, symbol)
                elif guard_error is None:
                    # the stored bars went through post_process when they were saved: compare like with like
                    seam_error = _check_seam(stored, df.set_axis(_server_clock(df.index)))
                    if seam_error is not None:
                        guard_error = (f"the fetch does not line up with the stored data ({seam_error}). Check the file "
                                       f"with okmich_quant_utils.ohlc_audit, or delete it to re-download in full")
                if guard_error is not None:
                    logger.error(f"Refusing {symbol}, nothing written: {guard_error}")
                    results[symbol] = False
                    continue

                if existing_df is not None:
                    merged_df = _merge_dataframes(existing_df, df)
                    logger.info(f"{symbol}: existing={len(existing_df)}, new={len(df)}, merged={len(merged_df)}")
                else:
                    merged_df = df
                    logger.info(f"{symbol}: no existing data, new={len(df)}")

                # Post-merge validation
                merge_error = _validate_post_merge(merged_df, existing_df, df, symbol)
                if merge_error is not None:
                    logger.error(merge_error)
                    results[symbol] = False
                    continue

                # Atomic write to final location
                if self.config.write_mode == WriteMode.HDF5:
                    self._save_merged_hdf5(merged_df, symbol)
                else:
                    self._save_merged_atomically(merged_df, symbol)

                # Metadata written ONLY after successful persist
                # Use index[-2] because the last bar may still be forming (unclosed candle)
                if len(merged_df) >= 2:
                    last_closed_dt = merged_df.index[-2]
                else:
                    last_closed_dt = merged_df.index[-1]

                sym_metadata["last_datetime"] = last_closed_dt
                sym_metadata["last_update"] = datetime.now(tz=standard_tz)
                sym_metadata["bars_count"] = len(merged_df)
                if self.config.write_mode == WriteMode.HDF5:
                    pending_metadata[symbol] = sym_metadata           # written once the run's store is published
                else:
                    self.metadata_handler.update_symbol_metadata(symbol, sym_metadata)

                logger.info(f"Successfully saved {len(merged_df)} total bars for {symbol}")
                results[symbol] = True

            except Exception as e:
                logger.error(f"Failed to fetch/save data for {symbol}: {e}", exc_info=True)
                results[symbol] = False

        if self._publish_hdf5():
            for symbol, sym_metadata in pending_metadata.items():
                self.metadata_handler.update_symbol_metadata(symbol, sym_metadata)
        else:
            for symbol in pending_metadata:
                results[symbol] = False

        # Summary
        success_count = sum(1 for v in results.values() if v)
        total_count = len(results)
        logger.info(f"Data fetch completed: {success_count}/{total_count} symbols successful")

        return results
