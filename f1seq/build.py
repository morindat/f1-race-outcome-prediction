"""Build the driver-lap modelling table from the cached OpenF1 data.

Outputs
-------
``data/processed/laps.parquet``
    One row per driver-lap, with causal features, race metadata and labels.
``data/processed/races.parquet``
    One row per race (session key, split, race length, field size).
``data/processed/data_quality.json``
    Counts of dropped / imputed values for the report.

Design notes
------------
* Every feature is constructed from information available at the end of the
  lap it belongs to.  Gaps use lap-end timestamps, position uses the last
  position sample before the lap ends, and lap-time deltas use expanding
  statistics only.
* The target (final classification) and the starting grid are never used as
  inputs, except for ``grid`` which is known before the race and is explicitly
  listed as an input feature in the assignment.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from .config import COMPOUNDS, DATA_PROCESSED, LAP_FEATURES, SEASONS, TEAM_LINEAGE
from .openf1 import jolpica_results, openf1

log = logging.getLogger("build")

LAP_COLUMNS = [
    "driver_number",
    "lap_number",
    "date_start",
    "lap_duration",
    "duration_sector_1",
    "duration_sector_2",
    "duration_sector_3",
    "is_pit_out_lap",
]

LAP_TIME_RANGE = (40.0, 600.0)   # seconds; excludes timing glitches / red-flag oddities


def _setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s | %(message)s"
    )


def _match_jolpica_round(jolpica: pd.DataFrame, race_date: pd.Timestamp) -> int:
    """Match an OpenF1 race to the Jolpica round with the nearest race date."""
    rounds = (
        jolpica.assign(date=pd.to_datetime(jolpica["race_date"], format="ISO8601"))
        .groupby("round")["date"]
        .first()
    )
    race_day = race_date.tz_localize(None).normalize() if race_date.tzinfo else race_date.normalize()
    deltas = (rounds - race_day).abs()
    return int(deltas.idxmin())


def _session_result(season: int, session_key: int, race_date: pd.Timestamp) -> pd.DataFrame:
    """Final classification with grid positions and a dense 1..N target.

    OpenF1 leaves ``position`` empty for drivers who retired without completing
    enough distance to be classified; those drivers are placed behind all
    classified cars, ordered by laps completed.  This mirrors the official
    classification rule closely enough for a regression target and is
    documented as a limitation.
    """
    res = openf1("session_result", session_key=session_key).copy()
    drivers = openf1("drivers", session_key=session_key)[
        ["driver_number", "name_acronym", "full_name", "team_name", "team_colour"]
    ]
    res = res.merge(drivers, on="driver_number", how="left")

    for flag in ("dnf", "dns", "dsq"):
        res[flag] = res[flag].astype("boolean").fillna(False).astype(bool)

    # Jolpica supplies the starting grid (OpenF1 has no grid endpoint).
    jolpica = jolpica_results(season)
    rnd = _match_jolpica_round(jolpica, race_date)
    grid = jolpica[jolpica["round"] == rnd][["driver_number", "grid", "driver_code"]]
    res = res.merge(grid, on="driver_number", how="left")

    n_starters = int((~res["dns"]).sum())
    res["grid_missing"] = res["grid"].isna().astype(float)
    res["grid"] = res["grid"].fillna(0).astype(float)
    res.loc[res["grid"] == 0, "grid"] = n_starters  # pit-lane start = back of grid

    res = res.sort_values("position", na_position="last").reset_index(drop=True)
    missing = res["position"].isna()
    max_pos = res["position"].max()
    if missing.any():
        # Retirements are ordered by distance completed; a DSQ entry may have
        # no lap count at all, in which case it is placed last.
        order = (
            res.loc[missing, "number_of_laps"]
            .fillna(-1)
            .rank(ascending=False, method="first")
        )
        res.loc[missing, "position"] = max_pos + order
    res["final_pos"] = res["position"].astype(int)

    # Sanity: exactly one winner, unique positions.
    assert (res["final_pos"] == 1).sum() == 1, "race must have exactly one winner"
    assert res["final_pos"].is_unique, "final positions must be unique"
    return res


def _lap_positions(laps: pd.DataFrame, session_key: int) -> tuple[pd.Series, int]:
    """Position at the end of every lap, from the OpenF1 position feed.

    Returns the filled series and the number of rows that had to fall back to
    the timing-derived order.
    """
    pos = openf1("position", session_key=session_key)
    if len(pos):
        pos = pos[["driver_number", "date", "position"]].copy()
        pos["date"] = pd.to_datetime(pos["date"], utc=True, format="ISO8601").astype("datetime64[ns, UTC]")
        pos = pos.dropna(subset=["position"]).sort_values("date")

    merged = pd.Series(np.nan, index=laps.index, dtype=float)
    for driver, grp in laps.groupby("driver_number"):
        if len(pos):
            p = pos[pos["driver_number"] == driver]
            if len(p):
                left = grp.sort_values("lap_end")
                aligned = pd.merge_asof(
                    left,
                    p,
                    left_on="lap_end",
                    right_on="date",
                    direction="backward",
                )
                # merge_asof returns a fresh RangeIndex; map back to the laps index.
                merged.loc[left.index] = aligned["position"].to_numpy()

    # Fallback: rank lap-end times within each lap.  This is correct whenever
    # every car completed the lap, which is true for the vast majority of rows.
    timing_order = laps.groupby(["lap_number"])["lap_end"].rank(method="first")
    n_fallback = int(merged.isna().sum())
    merged = merged.fillna(timing_order)
    return merged.astype(float), n_fallback


def build_race(record: pd.Series, season: int) -> tuple[pd.DataFrame, dict]:
    """Build the driver-lap table for a single race."""
    key = int(record["session_key"])
    lap = openf1("laps", session_key=key)[LAP_COLUMNS].copy()
    lap = lap.rename(columns={"date_start": "lap_start", "lap_duration": "lap_time"})
    lap["lap_start"] = pd.to_datetime(lap["lap_start"], utc=True, format="ISO8601").astype("datetime64[ns, UTC]")
    lap["is_pit_out"] = lap["is_pit_out_lap"].fillna(False).astype(int)
    lap = lap.drop(columns=["is_pit_out_lap"])

    stats = {"session_key": key, "raw_laps": int(len(lap))}
    lap = lap.dropna(subset=["lap_start", "lap_time"])
    lap = lap[lap["lap_time"].between(*LAP_TIME_RANGE)]
    lap = lap.drop_duplicates(["driver_number", "lap_number"]).sort_values(
        ["driver_number", "lap_number"]
    )
    lap["lap_end"] = (lap["lap_start"] + pd.to_timedelta(lap["lap_time"], unit="s")).astype("datetime64[ns, UTC]")
    stats["clean_laps"] = int(len(lap))

    # --- race metadata & labels -----------------------------------------
    res = _session_result(season, key, pd.Timestamp(record["date_start"]))
    race_length = int(res["number_of_laps"].max())
    n_starters = int((~res["dns"]).sum())
    stats.update(
        {
            "race_length": race_length,
            "n_starters": n_starters,
            "n_dnf": int(res["dnf"].sum()),
            "n_dns": int(res["dns"].sum()),
            "grid_missing": int(res["grid_missing"].sum()),
        }
    )

    # Drop laps beyond the official race distance (timing feed can carry an
    # extra in-lap / slow-down lap after the flag).
    lap = lap[lap["lap_number"] <= race_length]

    # --- positions --------------------------------------------------------
    position, n_fallback = _lap_positions(lap, key)
    lap["position"] = position
    stats["position_fallback_rows"] = n_fallback

    leader_end = lap.groupby("lap_number")["lap_end"].transform("min")
    lap["gap_to_leader"] = ((lap["lap_end"] - leader_end).dt.total_seconds()).clip(0, 180)
    lap = lap.sort_values(["lap_number", "lap_end"])
    lap["gap_to_ahead"] = (
        lap.groupby("lap_number")["lap_end"].diff().dt.total_seconds().clip(0, 60)
    )
    lap["gap_to_ahead"] = lap["gap_to_ahead"].fillna(0.0)
    lap = lap.sort_values(["driver_number", "lap_number"])

    # --- tyre / stint -----------------------------------------------------
    stints = openf1("stints", session_key=key)[
        ["driver_number", "stint_number", "lap_start", "lap_end", "compound", "tyre_age_at_start"]
    ]
    lap = lap.merge(stints, on="driver_number", how="left", suffixes=("", "_st"))
    in_stint = (lap["lap_number"] >= lap["lap_start_st"]) & (
        lap["lap_number"] <= lap["lap_end_st"]
    )
    lap = lap[in_stint | lap["stint_number"].isna()].copy()
    # If stints overlap on a pit lap, keep the later stint.
    lap = lap.sort_values(["driver_number", "lap_number", "stint_number"]).drop_duplicates(
        ["driver_number", "lap_number"], keep="last"
    )
    stats["laps_without_stint"] = int(lap["stint_number"].isna().sum())
    lap["tyre_age"] = (
        lap["tyre_age_at_start"].fillna(0)
        + (lap["lap_number"] - lap["lap_start_st"].fillna(lap["lap_number"]))
    )
    lap["compound"] = lap["compound"].fillna("UNKNOWN").str.upper()
    lap.loc[~lap["compound"].isin(COMPOUNDS), "compound"] = "UNKNOWN"
    for comp in ("SOFT", "MEDIUM", "HARD"):
        lap[f"compound_{comp.lower()}"] = (lap["compound"] == comp).astype(float)
    lap["compound_other"] = (~lap["compound"].isin(["SOFT", "MEDIUM", "HARD"])).astype(float)
    lap = lap.drop(columns=["lap_start_st", "lap_end_st"], errors="ignore")

    # --- pit stops --------------------------------------------------------
    pit = openf1("pit", session_key=key)
    pit_laps = set()
    if len(pit) and "lap_number" in pit:
        pit_laps = {
            (int(d), int(l))
            for d, l in pit[["driver_number", "lap_number"]].dropna().itertuples(index=False)
        }
    lap["is_pit_in"] = [
        int((int(d), int(l)) in pit_laps) for d, l in zip(lap["driver_number"], lap["lap_number"])
    ]
    last_pit = np.where(lap["is_pit_in"] == 1, lap["lap_number"], np.nan)
    lap["last_pit_lap"] = (
        pd.Series(last_pit, index=lap.index).groupby(lap["driver_number"]).ffill()
    )
    lap["laps_since_pit"] = lap["lap_number"] - lap["last_pit_lap"]
    lap["laps_since_pit"] = lap["laps_since_pit"].fillna(lap["lap_number"])
    lap = lap.drop(columns=["last_pit_lap"])

    # --- causal pace features --------------------------------------------
    lap["lap_delta_own"] = lap["lap_time"] - (
        lap.groupby("driver_number")["lap_time"].transform(lambda s: s.expanding().median())
    )
    field_median = lap.groupby("lap_number")["lap_time"].transform("median")
    lap["lap_delta_field"] = lap["lap_time"] - field_median

    # --- race context -----------------------------------------------------
    lap["lap_frac"] = lap["lap_number"] / race_length
    lap["laps_remaining_frac"] = (race_length - lap["lap_number"]) / race_length
    lap["pos_frac"] = (lap["position"] - 1) / (n_starters - 1)
    lap["pos_delta_grid"] = 0.0  # filled after the result merge below
    lap["field_size_frac"] = n_starters / 20.0
    lap["race_length"] = race_length
    lap["session_key"] = key
    lap["season"] = season
    lap["round"] = int(record["round"])
    lap["country"] = record["country"]
    lap["circuit"] = record["circuit"]
    lap["race_date"] = pd.Timestamp(record["date_start"])

    # --- merge labels and grid -------------------------------------------
    label_cols = [
        "driver_number",
        "name_acronym",
        "team_name",
        "grid",
        "grid_missing",
        "final_pos",
        "dnf",
        "dsq",
        "number_of_laps",
    ]
    lap = lap.merge(res[label_cols], on="driver_number", how="inner")
    lap["grid"] = lap["grid"].astype(float)
    lap["grid_frac"] = ((lap["grid"] - 1) / (n_starters - 1)).clip(0, 1)
    lap["pos_delta_grid"] = lap["grid"] - lap["position"]
    lap["team"] = lap["team_name"].map(TEAM_LINEAGE).fillna(lap["team_name"])
    lap["is_winner"] = (lap["final_pos"] == 1).astype(int)

    # Only keep features that were pre-declared plus metadata.
    keep = (
        ["session_key", "season", "round", "country", "circuit", "race_date",
         "driver_number", "name_acronym", "team", "lap_number", "lap_end",
         "position", "final_pos", "is_winner", "dnf", "grid", "grid_frac",
         "grid_missing", "field_size_frac", "race_length", "number_of_laps"]
        + LAP_FEATURES
    )
    lap = lap[keep]
    return lap, stats


def assign_split(laps: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Train on 2023, validate on the first half of 2024, test on the second."""
    laps = laps.copy()
    laps["split"] = "train"
    eval_races = (
        laps[laps["season"] != 2023][["session_key", "round", "race_date"]]
        .drop_duplicates()
        .sort_values("race_date")
        .reset_index(drop=True)
    )
    eval_races["split"] = np.where(
        eval_races["round"] <= len(eval_races) // 2, "val", "test"
    )
    mapping = dict(zip(eval_races["session_key"], eval_races["split"]))
    laps["split"] = laps["session_key"].map(mapping).fillna("train")
    return laps, {"val_races": int((eval_races["split"] == "val").sum()),
                  "test_races": int((eval_races["split"] == "test").sum())}


def main() -> None:
    _setup_logging()
    manifest = pd.read_csv(DATA_PROCESSED / "download_manifest.csv")
    manifest = manifest[manifest.get("usable", False)].copy()
    manifest = manifest[manifest["season"].isin(SEASONS)]
    log.info("building %d races", len(manifest))

    frames, per_race = [], []
    for _, rec in manifest.iterrows():
        try:
            lap, stats = build_race(rec, int(rec["season"]))
        except Exception as exc:
            log.exception("race %s failed: %s", rec["session_key"], exc)
            continue
        frames.append(lap)
        per_race.append(stats)
        log.info(
            "  %s %s: %d laps, %d drivers",
            rec["country"], str(rec["date_start"])[:10], len(lap), lap["driver_number"].nunique(),
        )

    laps = pd.concat(frames, ignore_index=True)
    laps, split_info = assign_split(laps)

    races = (
        laps.groupby(["session_key", "season", "round", "country", "race_date", "split"])
        .agg(
            race_length=("race_length", "first"),
            n_drivers=("driver_number", "nunique"),
            n_dnf=("dnf", "max"),
            winner=("name_acronym", lambda s: s.loc[laps.loc[s.index, "is_winner"] == 1].iloc[0]),
        )
        .reset_index()
        .sort_values("race_date")
    )

    laps.to_parquet(DATA_PROCESSED / "laps.parquet", index=False)
    races.to_parquet(DATA_PROCESSED / "races.parquet", index=False)

    quality = {
        **split_info,
        "races": int(len(races)),
        "races_by_split": races["split"].value_counts().to_dict(),
        "raw_lap_rows": int(sum(s["raw_laps"] for s in per_race)),
        "clean_lap_rows": int(len(laps)),
        "dropped_lap_rows": int(sum(s["raw_laps"] for s in per_race) - len(laps)),
        "laps_without_stint": int(sum(s["laps_without_stint"] for s in per_race)),
        "position_fallback_rows": int(sum(s["position_fallback_rows"] for s in per_race)),
        "dnf_rows": int(laps["dnf"].sum()),
        "grid_missing_rows": int(laps["grid_missing"].sum()),
        "nan_per_feature": {c: int(laps[c].isna().sum()) for c in LAP_FEATURES},
        "lap_time_range": list(LAP_TIME_RANGE),
        "per_race": per_race,
    }
    (DATA_PROCESSED / "data_quality.json").write_text(json.dumps(quality, indent=2, default=str))

    log.info("laps: %d rows, races: %d (%s)", len(laps), len(races), split_info)
    log.info("saved %s and %s", DATA_PROCESSED / "laps.parquet", DATA_PROCESSED / "races.parquet")


if __name__ == "__main__":
    main()
