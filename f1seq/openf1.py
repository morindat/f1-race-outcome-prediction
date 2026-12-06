"""Thin, cached client for the OpenF1 REST API and the Jolpica (Ergast) API.

Why not FastF1?  F1's live-timing archive started answering every request with
HTTP 401 in October 2026, so FastF1 can no longer download laps without an F1
TV subscription.  OpenF1 exposes the same underlying timing feed as a plain
REST API (lap times and sectors, positions, stints with compounds, pit stops,
session results), which is enough to build every feature this project needs.

Requests are cached per (endpoint, params) as Parquet files under
``data/raw/openf1`` so that the dataset build is reproducible offline after the
first download.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path

import pandas as pd
import requests

from .config import DATA_RAW, JOLPICA_BASE, OPENF1_BASE

log = logging.getLogger(__name__)

_RATE_LIMIT_S = 0.40      # OpenF1's free tier allows a few requests per second
_RETRIES = 5
_TIMEOUT = 60

_last_request = 0.0


def _throttle() -> None:
    global _last_request
    wait = _last_request + _RATE_LIMIT_S - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    _last_request = time.monotonic()


def _get_json(url: str, params: dict | None = None) -> object:
    """GET a JSON document with throttling and exponential backoff."""
    last_err: Exception | None = None
    for attempt in range(_RETRIES):
        _throttle()
        try:
            resp = requests.get(url, params=params, timeout=_TIMEOUT)
        except requests.RequestException as exc:  # network hiccup
            last_err = exc
            time.sleep(2**attempt)
            continue

        if resp.status_code == 404:
            return []
        if resp.status_code == 429 or resp.status_code >= 500:
            last_err = RuntimeError(f"HTTP {resp.status_code} for {resp.url}")
            retry_after = resp.headers.get("Retry-After")
            delay = float(retry_after) if retry_after else 2**attempt
            time.sleep(delay)
            continue
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code} for {resp.url}: {resp.text[:200]}")
        return resp.json()

    raise RuntimeError(f"Request failed after {_RETRIES} attempts: {url} ({last_err})")


def _cache_path(name: str, params: dict | None) -> Path:
    key = name if not params else f"{name}_{hashlib.md5(json.dumps(params, sort_keys=True).encode()).hexdigest()[:10]}"
    return DATA_RAW / f"{key}.parquet"


def _sanitize_for_parquet(df: pd.DataFrame) -> pd.DataFrame:
    """Make mixed-type / nested JSON columns Parquet-safe.

    Some OpenF1 fields mix numbers and text (e.g. ``gap_to_leader`` can be
    ``12.3`` or ``'+1 LAP'``), and the lap payload contains list-valued
    mini-sector columns.  Arrow cannot serialise those as-is, so nested values
    are JSON-encoded and mixed columns are cast to strings.
    """
    df = df.copy()
    for col in df.columns:
        if df[col].dtype != object:
            continue
        values = [v for v in df[col].tolist() if not _is_missing(v)]
        if not values:
            continue
        if any(isinstance(v, (list, dict)) for v in values):
            df[col] = df[col].map(
                lambda v: json.dumps(v) if isinstance(v, (list, dict)) else v
            )
            df[col] = df[col].astype("string")
        elif len({type(v) for v in values}) > 1:
            df[col] = df[col].astype("string")
    return df


def _is_missing(value: object) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):  # list / dict valued cells
        return False


def openf1(endpoint: str, *, refresh: bool = False, **params) -> pd.DataFrame:
    """Fetch an OpenF1 endpoint, caching the result as Parquet.

    ``params`` are passed as query parameters; ``session_key`` is the usual
    filter.  Empty responses are cached too, so re-running is cheap.
    """
    path = _cache_path(endpoint, params or None)
    if path.exists() and not refresh:
        return pd.read_parquet(path)

    data = _get_json(f"{OPENF1_BASE}/{endpoint}", params or None)
    if isinstance(data, dict):  # error payloads look like {"detail": ...}
        data = []
    df = _sanitize_for_parquet(pd.DataFrame(data))
    df.to_parquet(path, index=False)
    log.debug("cached %s %s -> %s rows", endpoint, params, len(df))
    return df


def jolpica_results(season: int) -> pd.DataFrame:
    """Race results (with starting grid) for a season, indexed by round.

    Jolpica is the community continuation of the Ergast API.  OpenF1 does not
    expose the starting grid, so grid positions come from here; the driver
    permanent number matches between the two sources.
    """
    path = _cache_path(f"jolpica_results_{season}", None)
    if path.exists():
        return pd.read_parquet(path)

    rows: list[dict] = []
    offset = 0
    while True:
        payload = _get_json(
            f"{JOLPICA_BASE}/{season}/results.json",
            {"limit": 100, "offset": offset},
        )
        races = payload["MRData"]["RaceTable"]["Races"]
        for race in races:
            for res in race["Results"]:
                rows.append(
                    {
                        "season": int(race["season"]),
                        "round": int(race["round"]),
                        "race_name": race["raceName"],
                        "race_date": race["date"],
                        "driver_number": int(res["number"]),
                        "driver_code": res["Driver"]["code"],
                        "constructor": res["Constructor"]["name"],
                        "grid": int(res["grid"]),
                        "finish_position": int(res["position"]),
                        "classified": res["positionText"],
                        "laps": int(res["laps"]),
                        "status": res["status"],
                    }
                )
        offset += 100
        total = int(payload["MRData"]["total"])
        if offset >= total:
            break

    df = pd.DataFrame(rows).drop_duplicates(["round", "driver_number"])
    df.to_parquet(path, index=False)
    return df


def race_sessions(season: int) -> pd.DataFrame:
    """All 'Race' sessions of a season, with cancelled/empty ones removed."""
    sessions = openf1("sessions", year=season, session_name="Race")
    sessions = sessions[sessions["year"] == season].copy()
    sessions = sessions.sort_values("date_start").reset_index(drop=True)
    sessions["round"] = range(1, len(sessions) + 1)
    return sessions
