"""Download and validate the OpenF1 race sessions used by the project.

Usage:
    python -m f1seq.download [--seasons 2023 2024] [--refresh]

Every endpoint is cached under ``data/raw/openf1``; the command is therefore
cheap to re-run and works offline once the cache exists.  A manifest with the
extracted row counts is written to ``data/processed/download_manifest.json``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from .config import DATA_PROCESSED, LOGS, SEASONS
from .openf1 import jolpica_results, openf1, race_sessions

log = logging.getLogger("download")

ENDPOINTS = ("drivers", "laps", "stints", "pit", "position", "session_result")


def _setup_logging() -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(LOGS / "download.log"),
        ],
    )


def download_season(season: int, refresh: bool = False) -> pd.DataFrame:
    """Download every race session of a season; return a manifest table."""
    sessions = race_sessions(season)
    jolpica_results(season)  # warm the grid/results cache
    log.info("season %d: %d race sessions announced", season, len(sessions))

    rows: list[dict] = []
    for _, sess in sessions.iterrows():
        key = int(sess["session_key"])
        record = {
            "season": season,
            "round": int(sess["round"]),
            "session_key": key,
            "meeting_key": int(sess["meeting_key"]),
            "country": sess["country_name"],
            "location": sess.get("location"),
            "circuit": sess.get("circuit_short_name"),
            "date_start": sess["date_start"],
        }
        try:
            for endpoint in ENDPOINTS:
                df = openf1(endpoint, refresh=refresh, session_key=key)
                record[f"n_{endpoint}"] = len(df)
        except Exception as exc:  # keep going, record the failure
            log.warning("session %s failed: %s", key, exc)
            record["error"] = str(exc)
            rows.append(record)
            continue

        # A usable race needs most of the field and a plausible number of laps.
        # (OpenF1 keeps placeholder sessions for cancelled events, e.g. Imola
        # 2023, which come back with a single dummy lap.)
        n_drivers = record["n_session_result"]
        ok = record["n_laps"] > 20 * n_drivers and n_drivers >= 15
        record["usable"] = bool(ok)
        if not ok:
            log.warning(
                "session %s (%s) looks unusable: %d laps, %d results",
                key, record["country"], record["n_laps"], n_drivers,
            )
        rows.append(record)
        log.info(
            "  %-18s %s: %4d laps, %2d drivers, %5d position samples%s",
            record["country"], record["date_start"][:10], record["n_laps"],
            n_drivers, record["n_position"], "" if ok else "  [SKIPPED]",
        )

    manifest = pd.DataFrame(rows)
    manifest.to_csv(DATA_PROCESSED / f"download_manifest_{season}.csv", index=False)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seasons", type=int, nargs="+", default=list(SEASONS))
    parser.add_argument("--refresh", action="store_true", help="ignore the cache")
    args = parser.parse_args()

    _setup_logging()
    manifests = [download_season(s, refresh=args.refresh) for s in args.seasons]
    manifest = pd.concat(manifests, ignore_index=True)
    manifest.to_csv(DATA_PROCESSED / "download_manifest.csv", index=False)

    usable = manifest[manifest.get("usable", False)]
    summary = {
        "seasons": args.seasons,
        "sessions_announced": int(len(manifest)),
        "sessions_usable": int(len(usable)),
        "driver_laps": int(usable["n_laps"].sum()),
        "total_laps_downloaded": int(manifest["n_laps"].sum()),
        "positions": int(usable["n_position"].sum()),
        "pit_stops": int(usable["n_pit"].sum()),
        "stints": int(usable["n_stints"].sum()),
    }
    (DATA_PROCESSED / "download_summary.json").write_text(json.dumps(summary, indent=2))
    log.info("summary: %s", summary)


if __name__ == "__main__":
    main()
