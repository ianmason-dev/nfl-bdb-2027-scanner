"""Build a small, interpretable Combine movement scanner from the BDB 2027 archive.

Usage:
  python analyze.py /path/to/nfl-big-data-bowl-2027.zip

The script reads CSV members directly from the zip archive and writes compact
tables and a validation chart beside this file (or to --out-dir).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import pairwise_distances
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


MEMBER_PREFIX = "nfl-big-data-bowl-2027/"
COMMON_DRILLS = {"FORTY_YARD_DASH", "THREE_CONE_DRILL", "SHORT_SHUTTLE"}
POSITION_TYPES = {"WR": "SKILL_DRILLS_WR", "DB": "SKILL_DRILLS_DB"}
POSITION_DRILLS = {
    "WR": {"POST_CORNER_ROUTE_RIGHT", "DAGGER_ROUTE_LEFT", "GO_ROUTE_RIGHT", "SLOT_SAIL_ROUTE_RIGHT", "COMEBACK_ROUTE_RIGHT", "SLOT_STRIKE_ROUTE_LEFT", "CURL_ROUTE_RIGHT", "RED_ZONE_FADE_RIGHT", "SPEED_OUT_ROUTE_LEFT", "SLANT_ROUTE_LEFT", "CIRCUS_ROUTE_LEFT", "POST_CORNER_ROUTE_LEFT", "SPEED_OUT_LEFT"},
    "DB": {"BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION", "BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL", "W_DRILL", "BOX_DRILL"},
}
BASELINE = ["forty", "ten_yd_split", "three_cone", "short_shuttle", "vertical", "broad_jump", "combine_height", "combine_weight"]
SENSOR = ["position_braking_rate", "position_reaccel_rate", "position_path_efficiency", "position_turn_total"]
RIDGE_ALPHAS = [.1, 1, 3, 10, 30, 100]


def read_member(source, filename: str, usecols=None) -> pd.DataFrame:
    if isinstance(source, zipfile.ZipFile):
        with source.open(MEMBER_PREFIX + filename) as stream:
            return pd.read_csv(stream, usecols=usecols, low_memory=False)
    root = Path(source)
    candidate = root / MEMBER_PREFIX / filename
    if not candidate.exists():
        candidate = root / filename
    return pd.read_csv(candidate, usecols=usecols, low_memory=False)


@contextlib.contextmanager
def open_member(source, filename: str):
    if isinstance(source, zipfile.ZipFile):
        with source.open(MEMBER_PREFIX + filename) as stream:
            yield stream
    else:
        root = Path(source)
        candidate = root / MEMBER_PREFIX / filename
        if not candidate.exists():
            candidate = root / filename
        with candidate.open("rb") as stream:
            yield stream


def truth_count(values: pd.Series) -> int:
    return values.astype("string").str.upper().eq("TRUE").sum()


def zscore(values: pd.Series) -> pd.Series:
    sd = values.std(ddof=0)
    if pd.isna(sd) or sd == 0:
        return pd.Series(0.0, index=values.index)
    return (values - values.mean()) / sd


def get_cohort(zf: zipfile.ZipFile) -> pd.DataFrame:
    combine = read_member(zf, "combine_results.csv")
    combine["nfl_id"] = combine["nfl_id"].astype(str)
    combine["draft_year"] = pd.to_numeric(combine["draft_year"], errors="coerce").astype("Int64")
    combine = combine[combine["combine_position"].isin(["WR", "DB"])].copy()

    players = read_member(zf, "players.csv", ["nfl_id", "nfl_position", "display_name"])
    players["nfl_id"] = players["nfl_id"].astype(str)
    return combine.merge(players, on="nfl_id", how="left", validate="one_to_one")


def build_sensor_features(zf: zipfile.ZipFile, cohort: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    tracking = read_member(
        zf,
        "combine_tracking.csv",
        ["draft_year", "event_id", "nfl_id", "entity_type", "time", "drill_type", "drill_name", "attempt", "x", "y", "s", "a", "dir"],
    )
    tracking["nfl_id"] = tracking["nfl_id"].astype(str)
    tracking["draft_year"] = pd.to_numeric(tracking["draft_year"], errors="coerce").astype("Int64")
    allowed = cohort[["nfl_id", "draft_year", "combine_position"]]
    tracking = tracking.merge(allowed, on=["nfl_id", "draft_year"], how="inner", validate="many_to_one")
    tracking = tracking[tracking["entity_type"].eq("PLAYER")].copy()
    wr_position_drill = tracking["combine_position"].eq("WR") & tracking["drill_type"].eq(POSITION_TYPES["WR"]) & tracking["drill_name"].isin(POSITION_DRILLS["WR"])
    db_position_drill = tracking["combine_position"].eq("DB") & tracking["drill_type"].eq(POSITION_TYPES["DB"]) & tracking["drill_name"].isin(POSITION_DRILLS["DB"])
    tracking = tracking[tracking["drill_type"].isin(COMMON_DRILLS) | wr_position_drill | db_position_drill].copy()
    tracking["time"] = pd.to_datetime(tracking["time"], errors="coerce")
    for col in ["x", "y", "s", "a", "dir"]:
        tracking[col] = pd.to_numeric(tracking[col], errors="coerce")
    keys = ["draft_year", "nfl_id", "combine_position", "drill_type", "drill_name", "attempt", "event_id"]
    tracking = tracking.sort_values(keys + ["time"])
    tracking["dt"] = tracking.groupby(keys, dropna=False)["time"].diff().dt.total_seconds()
    tracking["s_smooth"] = tracking.groupby(keys, dropna=False)["s"].transform(
        lambda values: values.rolling(3, center=True, min_periods=1).median()
    )
    tracking["s_3frames_ago"] = tracking.groupby(keys, dropna=False)["s_smooth"].shift(3)
    tracking["time_3frames_ago"] = tracking.groupby(keys, dropna=False)["time"].shift(3)
    tracking["dt_3frames"] = (tracking["time"] - tracking["time_3frames_ago"]).dt.total_seconds()
    tracking["speed_rate_3frames"] = (tracking["s_smooth"] - tracking["s_3frames_ago"]) / tracking["dt_3frames"].where(tracking["dt_3frames"].gt(0))
    tracking["step_distance"] = np.hypot(
        tracking.groupby(keys, dropna=False)["x"].diff(), tracking.groupby(keys, dropna=False)["y"].diff()
    )
    turns = tracking.groupby(keys, dropna=False)["dir"].diff()
    tracking["turn_abs"] = ((turns + 180) % 360 - 180).abs().where(tracking["s_smooth"].gt(.5), 0)
    tracking["family"] = np.select(
        [tracking["drill_type"].eq("FORTY_YARD_DASH"), tracking["drill_type"].isin(["THREE_CONE_DRILL", "SHORT_SHUTTLE"])],
        ["forty", "agility"],
        default="position",
    )

    attempt_keys = keys + ["family"]
    attempt = tracking.groupby(attempt_keys, dropna=False).agg(
        start_x=("x", "first"), start_y=("y", "first"), end_x=("x", "last"), end_y=("y", "last"),
        path_length=("step_distance", "sum"), top_speed=("s", lambda values: values.quantile(.95)),
        low_speed_rate=("speed_rate_3frames", lambda values: values.quantile(.10)),
        high_speed_rate=("speed_rate_3frames", lambda values: values.quantile(.90)),
        turn_total=("turn_abs", "sum"),
    ).reset_index()
    attempt["displacement"] = np.hypot(attempt["end_x"] - attempt["start_x"], attempt["end_y"] - attempt["start_y"])
    attempt["path_efficiency"] = attempt["displacement"] / attempt["path_length"].where(attempt["path_length"].gt(0))
    attempt["braking_rate"] = (-attempt["low_speed_rate"]).clip(lower=0)
    attempt["reaccel_rate"] = attempt["high_speed_rate"].clip(lower=0)

    # Give each player one median per drill before normalizing, so repeated
    # attempts do not give that prospect extra weight in the peer comparison.
    family_metrics = {"forty": ["top_speed"], "agility": ["braking_rate", "reaccel_rate", "path_efficiency", "turn_total"], "position": ["braking_rate", "reaccel_rate", "path_efficiency", "turn_total"]}
    raw_metrics = sorted({metric for metrics in family_metrics.values() for metric in metrics})
    drill_player = attempt.groupby(["draft_year", "nfl_id", "combine_position", "drill_name", "family"], dropna=False)[raw_metrics].median().reset_index()
    for metric in raw_metrics:
        drill_player[f"{metric}_z"] = drill_player.groupby(["draft_year", "combine_position", "drill_name"])[metric].transform(
            lambda values: (values - values.mean()) / values.std(ddof=0) if values.std(ddof=0) else 0.0
        )
    pieces = []
    for family, metrics in family_metrics.items():
        zcols = [f"{metric}_z" for metric in metrics]
        part = drill_player[drill_player["family"].eq(family)].groupby(["draft_year", "nfl_id", "combine_position"])[zcols].median()
        part.columns = [f"{family}_{metric}" for metric in metrics]
        pieces.append(part)
    features = pd.concat(pieces, axis=1).reset_index()
    return features, attempt


def build_rookie_outcomes(zf: zipfile.ZipFile, cohort: pd.DataFrame) -> pd.DataFrame:
    games = read_member(zf, "games.csv", ["game_id", "season", "season_type"])
    games = games[games["season_type"].eq("REG")].copy()
    games["draft_year"] = pd.to_numeric(games["season"], errors="coerce").astype("Int64")
    games["game_id"] = games["game_id"].astype(str)
    pp = read_member(
        zf,
        "player_play.csv",
        ["game_id", "team_abbr", "nfl_id", "possession_team", "route_ran", "target", "rec_yards", "separation_at_pass_forward", "coverage_assignment", "tackle"],
    )
    pp["game_id"] = pp["game_id"].astype(str)
    pp["nfl_id"] = pp["nfl_id"].astype(str)
    pp = pp.merge(games[["game_id", "draft_year"]], on="game_id", how="inner")
    targets = cohort[["nfl_id", "draft_year", "combine_position", "nfl_position", "display_name"]]
    pp = pp.merge(targets, on=["nfl_id", "draft_year"], how="inner", validate="many_to_one")

    wr = pp[pp["combine_position"].eq("WR")].copy()
    wr["route_ran"] = wr["route_ran"].astype("string")
    wr = wr[wr["route_ran"].notna() & wr["route_ran"].str.upper().ne("NA") & wr["route_ran"].str.strip().ne("")]
    wr["rec_yards"] = pd.to_numeric(wr["rec_yards"], errors="coerce").fillna(0)
    wr_agg = wr.groupby(["draft_year", "nfl_id", "combine_position", "nfl_position", "display_name"]).agg(
        rookie_routes=("route_ran", "size"), rookie_targets=("target", truth_count), rookie_rec_yards=("rec_yards", "sum"),
        avg_route_separation=("separation_at_pass_forward", "median"),
    ).reset_index()
    wr_base = cohort[cohort["combine_position"].eq("WR")][["draft_year", "nfl_id", "combine_position", "nfl_position", "display_name"]]
    wr_agg = wr_base.merge(wr_agg, on=["draft_year", "nfl_id", "combine_position", "nfl_position", "display_name"], how="left")
    for col in ["rookie_routes", "rookie_targets", "rookie_rec_yards"]:
        wr_agg[col] = wr_agg[col].fillna(0)
    wr_agg["target_rate"] = wr_agg["rookie_targets"] / wr_agg["rookie_routes"].replace(0, np.nan)
    wr_agg["yards_per_route"] = wr_agg["rookie_rec_yards"] / wr_agg["rookie_routes"].replace(0, np.nan)
    wr_agg[["target_rate", "yards_per_route"]] = wr_agg[["target_rate", "yards_per_route"]].fillna(0)
    wr_agg["outcome_score"] = np.nan
    wr_agg["outcome_type"] = "WR rookie role and production"

    db = pp[pp["combine_position"].eq("DB")].copy()
    defensive = db[db["team_abbr"].notna() & db["possession_team"].notna() & db["team_abbr"].ne(db["possession_team"])].copy()
    defensive["is_coverage"] = defensive["coverage_assignment"].notna() & defensive["coverage_assignment"].astype("string").str.upper().ne("NA")
    defensive["is_tackle"] = defensive["tackle"].astype("string").str.upper().eq("TRUE")
    db_agg = defensive.groupby(["draft_year", "nfl_id", "combine_position", "nfl_position", "display_name"]).agg(
        rookie_defensive_plays=("game_id", "size"), rookie_coverage_assignments=("is_coverage", "sum"), rookie_tackles=("is_tackle", "sum")
    ).reset_index()
    db_base = cohort[cohort["combine_position"].eq("DB")][["draft_year", "nfl_id", "combine_position", "nfl_position", "display_name"]]
    db_agg = db_base.merge(db_agg, on=["draft_year", "nfl_id", "combine_position", "nfl_position", "display_name"], how="left")
    for col in ["rookie_defensive_plays", "rookie_coverage_assignments", "rookie_tackles"]:
        db_agg[col] = db_agg[col].fillna(0)
    db_agg["tackles_per_100_def_plays"] = 100 * db_agg["rookie_tackles"] / db_agg["rookie_defensive_plays"].replace(0, np.nan)
    db_agg["outcome_score"] = np.nan
    db_agg["outcome_type"] = "DB rookie defensive role"

    outcomes = pd.concat([wr_agg, db_agg], ignore_index=True, sort=False)
    for pos, part_idx in outcomes.groupby(["combine_position", "draft_year"]).groups.items():
        pos_name, year = pos
        if pos_name == "WR":
            part = outcomes.loc[part_idx]
            components = pd.DataFrame({
                "route_opportunity": np.log1p(part["rookie_routes"]),
                "target_rate": part["target_rate"],
                "yards_per_route": part["yards_per_route"],
            }, index=part.index)
            outcomes.loc[part_idx, "outcome_score"] = sum(zscore(components[c]) for c in components.columns) / len(components.columns)
        else:
            part = outcomes.loc[part_idx]
            outcomes.loc[part_idx, "outcome_score"] = zscore(np.log1p(part["rookie_defensive_plays"]))
    return outcomes


def build_game_movement(source, cohort: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Measure each prospect's pre-pass movement on rookie-season NFL plays.

    Event timestamps are play-level and are collected from all players. We then
    cut target-player tracking from ball snap through pass forward, giving WRs
    route movement and DBs coverage movement on pass plays.
    """
    games = read_member(source, "games.csv", ["game_id", "season", "season_type"])
    games = games[games["season_type"].eq("REG")].copy()
    games["draft_year"] = pd.to_numeric(games["season"], errors="coerce").astype("Int64")
    games["game_id"] = games["game_id"].astype(str)
    play = read_member(
        source,
        "player_play.csv",
        ["game_id", "play_id", "team_abbr", "nfl_id", "possession_team", "route_ran", "target", "rec_yards", "separation_at_pass_forward", "coverage_assignment", "cushion"],
    )
    play["game_id"] = play["game_id"].astype(str)
    play["play_id"] = pd.to_numeric(play["play_id"], errors="coerce").astype("Int64")
    play["nfl_id"] = play["nfl_id"].astype(str)
    play = play.merge(games[["game_id", "draft_year"]], on="game_id", how="inner")
    play = play.merge(cohort[["nfl_id", "draft_year", "combine_position"]], on=["nfl_id", "draft_year"], how="inner", validate="many_to_one")
    wr = play[play["combine_position"].eq("WR")].copy()
    wr_route = wr[wr["route_ran"].notna() & wr["route_ran"].astype("string").str.upper().ne("NA") & wr["route_ran"].astype("string").str.strip().ne("")]
    db = play[play["combine_position"].eq("DB")].copy()
    db_cov = db[db["team_abbr"].notna() & db["possession_team"].notna() & db["team_abbr"].ne(db["possession_team"])]
    db_cov = db_cov[db_cov["coverage_assignment"].notna() & db_cov["coverage_assignment"].astype("string").str.upper().ne("NA") & db_cov["coverage_assignment"].astype("string").str.upper().ne("NO_ASSIGNMENT")]
    metadata = pd.concat([wr_route, db_cov], ignore_index=True, sort=False)
    metadata["play_id"] = metadata["play_id"].astype("int64")
    keys = ["game_id", "play_id", "nfl_id"]
    metadata = metadata.drop_duplicates(keys)
    event_targets = metadata[["game_id", "play_id"]].drop_duplicates()

    track_parts, event_parts = [], []
    for year in (2023, 2024, 2025):
        year_meta = metadata[metadata["draft_year"].eq(year)]
        if year_meta.empty:
            continue
        ids = set(year_meta["nfl_id"])
        plays = year_meta[["game_id", "play_id"]].drop_duplicates()
        filename = f"game_tracking_{year}.csv"
        with open_member(source, filename) as stream:
            chunks = pd.read_csv(stream, usecols=["game_id", "play_id", "nfl_id", "time", "x", "y", "s", "dir", "event"], chunksize=250_000, low_memory=False)
            for chunk in chunks:
                chunk["game_id"] = chunk["game_id"].astype(str)
                chunk["play_id"] = pd.to_numeric(chunk["play_id"], errors="coerce").astype("Int64")
                chunk["nfl_id"] = chunk["nfl_id"].astype(str)
                event_rows = chunk[chunk["event"].isin(["ball_snap", "pass_forward"])][["game_id", "play_id", "time", "event"]]
                if not event_rows.empty:
                    event_rows = event_rows.merge(plays, on=["game_id", "play_id"], how="inner")
                    if not event_rows.empty:
                        event_parts.append(event_rows)
                player_rows = chunk[chunk["nfl_id"].isin(ids)]
                if not player_rows.empty:
                    player_rows = player_rows.merge(year_meta, on=keys, how="inner", validate="many_to_one")
                    if not player_rows.empty:
                        track_parts.append(player_rows)

    if not track_parts or not event_parts:
        return pd.DataFrame(), pd.DataFrame()
    tracks = pd.concat(track_parts, ignore_index=True)
    events = pd.concat(event_parts, ignore_index=True)
    events["time"] = pd.to_datetime(events["time"], errors="coerce")
    bounds = events.pivot_table(index=["game_id", "play_id"], columns="event", values="time", aggfunc="min").reset_index()
    if "ball_snap" not in bounds or "pass_forward" not in bounds:
        return pd.DataFrame(), pd.DataFrame()
    bounds = bounds.rename(columns={"ball_snap": "snap_time", "pass_forward": "pass_time"})
    tracks["time"] = pd.to_datetime(tracks["time"], errors="coerce")
    tracks = tracks.merge(bounds[["game_id", "play_id", "snap_time", "pass_time"]], on=["game_id", "play_id"], how="inner")
    tracks = tracks[tracks["pass_time"].gt(tracks["snap_time"]) & tracks["time"].ge(tracks["snap_time"]) & tracks["time"].le(tracks["pass_time"])].copy()
    for col in ["x", "y", "s", "dir"]:
        tracks[col] = pd.to_numeric(tracks[col], errors="coerce")
    tracks = tracks.sort_values(keys + ["time"])
    tracks["s_smooth"] = tracks.groupby(keys)["s"].transform(lambda values: values.rolling(3, center=True, min_periods=1).median())
    tracks["time_3frames_ago"] = tracks.groupby(keys)["time"].shift(3)
    tracks["speed_3frames_ago"] = tracks.groupby(keys)["s_smooth"].shift(3)
    tracks["dt_3frames"] = (tracks["time"] - tracks["time_3frames_ago"]).dt.total_seconds()
    tracks["speed_rate_3frames"] = (tracks["s_smooth"] - tracks["speed_3frames_ago"]) / tracks["dt_3frames"].where(tracks["dt_3frames"].gt(0))
    tracks["step_distance"] = np.hypot(tracks.groupby(keys)["x"].diff(), tracks.groupby(keys)["y"].diff())
    angle_change = tracks.groupby(keys)["dir"].diff()
    tracks["turn_abs"] = ((angle_change + 180) % 360 - 180).abs().where(tracks["s_smooth"].gt(.5), 0)
    movement = tracks.groupby(keys + ["draft_year", "combine_position"]).agg(
        track_frames=("time", "size"), start_x=("x", "first"), start_y=("y", "first"), end_x=("x", "last"), end_y=("y", "last"),
        path_length=("step_distance", "sum"), game_top_speed=("s", lambda values: values.quantile(.95)),
        game_low_speed_rate=("speed_rate_3frames", lambda values: values.quantile(.10)),
        game_high_speed_rate=("speed_rate_3frames", lambda values: values.quantile(.90)),
        game_turn_total=("turn_abs", "sum"),
        snap_to_pass_seconds=("time", lambda values: (values.max() - values.min()).total_seconds()),
        route_ran=("route_ran", "first"), target=("target", "first"), rec_yards=("rec_yards", "first"),
        separation=("separation_at_pass_forward", "first"), coverage_assignment=("coverage_assignment", "first"), cushion=("cushion", "first"),
    ).reset_index()
    movement["game_path_efficiency"] = np.hypot(movement["end_x"] - movement["start_x"], movement["end_y"] - movement["start_y"]) / movement["path_length"].where(movement["path_length"].gt(0))
    movement["game_braking_rate"] = (-movement["game_low_speed_rate"]).clip(lower=0)
    movement["game_reaccel_rate"] = movement["game_high_speed_rate"].clip(lower=0)
    movement = movement[movement["track_frames"].ge(5)].copy()

    player_keys = ["draft_year", "nfl_id", "combine_position"]
    aggregate = movement.groupby(player_keys).agg(
        rookie_tracked_pass_plays=("play_id", "nunique"), game_top_speed=("game_top_speed", "median"),
        game_braking_rate=("game_braking_rate", "median"), game_reaccel_rate=("game_reaccel_rate", "median"),
        game_path_efficiency=("game_path_efficiency", "median"), game_turn_total=("game_turn_total", "median"), game_route_separation=("separation", "median"),
        game_cushion=("cushion", "median"), game_snap_to_pass_seconds=("snap_to_pass_seconds", "median"),
    ).reset_index()
    return aggregate, movement


def build_movement_transfer(roster: pd.DataFrame, game_movement: pd.DataFrame) -> pd.DataFrame:
    mapping = {
        "braking": ("position_braking_rate", "game_braking_rate"),
        "reacceleration": ("position_reaccel_rate", "game_reaccel_rate"),
        "path_efficiency": ("position_path_efficiency", "game_path_efficiency"),
        "turn_total": ("position_turn_total", "game_turn_total"),
    }
    merged = roster.merge(game_movement, on=["draft_year", "nfl_id", "combine_position"], how="left")
    rows = []
    def rho_for(sample: pd.DataFrame, x_col: str, y_col: str) -> float:
        if len(sample) < 5 or sample[x_col].nunique() < 2 or sample[y_col].nunique() < 2:
            return np.nan
        return float(spearmanr(sample[x_col], sample[y_col]).statistic)

    def bootstrap_year(sample: pd.DataFrame, x_col: str, y_col: str, seed: int) -> tuple[float, float]:
        rng = np.random.default_rng(seed)
        vals = []
        for _ in range(1000):
            boot_sample = sample.iloc[rng.integers(0, len(sample), size=len(sample))]
            val = rho_for(boot_sample, x_col, y_col)
            if pd.notna(val):
                vals.append(val)
        return tuple(np.quantile(vals, [.025, .975])) if vals else (np.nan, np.nan)

    for pos in ["WR", "DB"]:
        group = merged[merged["combine_position"].eq(pos)]
        for trait, (combine_col, game_col) in mapping.items():
            class_samples = []
            for year, year_group in group.groupby("draft_year"):
                sample = year_group[[combine_col, game_col]].dropna()
                rho = rho_for(sample, combine_col, game_col)
                lo, hi = bootstrap_year(sample, combine_col, game_col, 2027 + int(year) + len(rows)) if len(sample) >= 5 else (np.nan, np.nan)
                rows.append({"position": pos, "draft_year": int(year), "trait": trait, "n": len(sample), "spearman_r": rho,
                             "bootstrap_95pct_low": lo, "bootstrap_95pct_high": hi, "pooling": "within-class Spearman"})
                if len(sample) >= 5 and pd.notna(rho):
                    class_samples.append((int(year), sample, rho, max(len(sample) - 3, 1)))
            if not class_samples:
                continue
            def fixed_effect_rho(entries):
                vals = [(np.arctanh(np.clip(item[2], -.999, .999)), item[3]) for item in entries if pd.notna(item[2])]
                return float(np.tanh(sum(z * weight for z, weight in vals) / sum(weight for _, weight in vals)))
            pooled = fixed_effect_rho(class_samples)
            rng = np.random.default_rng(72027 + len(rows))
            pooled_boot = []
            for _ in range(1000):
                entries = []
                for year, sample, _, weight in class_samples:
                    boot_sample = sample.iloc[rng.integers(0, len(sample), size=len(sample))]
                    boot_rho = rho_for(boot_sample, combine_col, game_col)
                    if pd.notna(boot_rho):
                        entries.append((year, boot_sample, boot_rho, weight))
                if entries:
                    pooled_boot.append(fixed_effect_rho(entries))
            lo, hi = np.quantile(pooled_boot, [.025, .975]) if pooled_boot else (np.nan, np.nan)
            rows.append({"position": pos, "draft_year": "all", "trait": trait,
                         "n": sum(len(item[1]) for item in class_samples), "spearman_r": pooled,
                         "bootstrap_95pct_low": lo, "bootstrap_95pct_high": hi,
                         "pooling": "class-stratified Fisher-z"})
    return pd.DataFrame(rows)


def run_validation(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    reports = []
    predictions = []
    selections = []
    for pos in ["WR", "DB"]:
        group = frame[frame["combine_position"].eq(pos)].copy()
        train = group[group["draft_year"].isin([2023, 2024])].dropna(subset=["outcome_score"])
        calibration_train = group[group["draft_year"].eq(2023)].dropna(subset=["outcome_score"])
        calibration_valid = group[group["draft_year"].eq(2024)].dropna(subset=["outcome_score"])
        scan = group[group["draft_year"].eq(2025)].copy()
        test = scan.dropna(subset=["outcome_score"])
        if len(train) < 10 or len(test) < 5 or scan.empty or calibration_train.empty or calibration_valid.empty:
            continue
        y_train = train["outcome_score"].astype(float)
        y_test = test["outcome_score"].astype(float)
        for model_number, (model_name, columns) in enumerate([("traditional_only", BASELINE), ("traditional_plus_sensor", BASELINE + SENSOR)]):
            choices = []
            for alpha in RIDGE_ALPHAS:
                calibration_model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=alpha))
                calibration_model.fit(calibration_train[columns], calibration_train["outcome_score"].astype(float))
                calibration_pred = calibration_model.predict(calibration_valid[columns])
                calibration_mae = mean_absolute_error(calibration_valid["outcome_score"].astype(float), calibration_pred)
                choices.append((float(calibration_mae), alpha))
                selections.append({"position": pos, "model": model_name, "alpha": alpha, "validation_year": 2024,
                                   "fit_year": 2023, "validation_n": len(calibration_valid), "validation_mae": float(calibration_mae)})
            calibration_mae, selected_alpha = min(choices, key=lambda result: (result[0], -result[1]))
            model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=selected_alpha))
            model.fit(train[columns], y_train)
            pred = model.predict(scan[columns])
            eval_idx = scan["outcome_score"].notna().to_numpy()
            pred_eval = pred[eval_idx]
            corr = spearmanr(y_test, pred_eval).statistic if len(test) > 2 else np.nan
            rng = np.random.default_rng(2027 + model_number + (1 if pos == "DB" else 0))
            boot = []
            for _ in range(250):
                sampled = train.iloc[rng.integers(0, len(train), size=len(train))]
                boot_model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=selected_alpha))
                boot_model.fit(sampled[columns], sampled["outcome_score"].astype(float))
                boot.append(boot_model.predict(scan[columns]))
            boot = np.asarray(boot)
            lower, upper = np.quantile(boot, .10, axis=0), np.quantile(boot, .90, axis=0)
            reports.append({
                "position": pos, "model": model_name, "train_n_2023_2024": len(train), "scan_n_2025": len(scan), "evaluated_n_2025": len(test),
                "alpha_selected_on_2024": selected_alpha, "selection_mae_2024": float(calibration_mae),
                "test_mae": float(mean_absolute_error(y_test, pred_eval)), "test_spearman": float(corr) if pd.notna(corr) else None,
            })
            predictions.extend({"combine_position": pos, "draft_year": int(row.draft_year), "nfl_id": row.nfl_id,
                                "display_name": row.display_name, "model": model_name,
                                "actual_score": float(row.outcome_score) if pd.notna(row.outcome_score) else None,
                                "predicted_score": float(p), "bootstrap_10pct": float(lo), "bootstrap_90pct": float(hi),
                                "ridge_alpha": selected_alpha, "outcome_observed": bool(pd.notna(row.outcome_score))}
                               for row, p, lo, hi in zip(scan.itertuples(), pred, lower, upper))
    return pd.DataFrame(reports), pd.DataFrame(predictions), pd.DataFrame(selections)


def build_historical_comparables(frame: pd.DataFrame, top_k: int = 3) -> pd.DataFrame:
    """For each prospect, find the closest sensor profiles in earlier classes."""
    records = []
    for pos in ["WR", "DB"]:
        group = frame[frame["combine_position"].eq(pos)].copy()
        for year in sorted(group["draft_year"].dropna().unique()):
            prospects = group[group["draft_year"].eq(year)]
            history = group[group["draft_year"].lt(year)]
            if history.empty:
                continue
            transform = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
            hist_x = transform.fit_transform(history[SENSOR])
            prospect_x = transform.transform(prospects[SENSOR])
            distances = pairwise_distances(prospect_x, hist_x)
            for prospect_index, (_, prospect) in enumerate(prospects.iterrows()):
                order = np.argsort(distances[prospect_index])[:min(top_k, len(history))]
                for rank, hist_index in enumerate(order, start=1):
                    comp = history.iloc[hist_index]
                    records.append({
                        "position": pos, "prospect": prospect["display_name"], "prospect_id": prospect["nfl_id"],
                        "draft_year": int(year), "rank": rank, "historical_comp": comp["display_name"],
                        "historical_comp_id": comp["nfl_id"], "historical_year": int(comp["draft_year"]),
                        "sensor_distance": float(distances[prospect_index, hist_index]),
                        "historical_rookie_outcome_score": float(comp["outcome_score"]) if pd.notna(comp["outcome_score"]) else None,
                    })
    return pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "outputs")
    args = parser.parse_args()
    if not args.archive.exists():
        parser.error(f"archive or extracted dataset folder not found: {args.archive}")
    if args.archive.is_file() and not zipfile.is_zipfile(args.archive):
        parser.error(f"input file is not a valid zip archive: {args.archive}")
    if not args.archive.is_file() and not args.archive.is_dir():
        parser.error(f"input must be a zip archive or dataset folder: {args.archive}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.archive.is_file():
        with zipfile.ZipFile(args.archive) as zf:
            cohort = get_cohort(zf)
            sensor, attempts = build_sensor_features(zf, cohort)
            outcomes = build_rookie_outcomes(zf, cohort)
    else:
        cohort = get_cohort(args.archive)
        sensor, attempts = build_sensor_features(args.archive, cohort)
        outcomes = build_rookie_outcomes(args.archive, cohort)

    roster = cohort.merge(sensor, on=["draft_year", "nfl_id", "combine_position"], how="left")
    roster = roster.merge(outcomes, on=["draft_year", "nfl_id", "combine_position", "nfl_position", "display_name"], how="left")
    validation, predictions, alpha_selection = run_validation(roster)
    neighbors = build_historical_comparables(roster)
    coverage_cols = ["forty_top_speed"] + SENSOR + ["agility_braking_rate", "agility_reaccel_rate", "agility_path_efficiency"]
    sensor_coverage = roster.groupby(["draft_year", "combine_position"])[coverage_cols].agg(lambda values: values.notna().mean()).reset_index()
    if args.archive.is_file():
        with zipfile.ZipFile(args.archive) as zf:
            game_movement, game_movement_plays = build_game_movement(zf, cohort)
    else:
        game_movement, game_movement_plays = build_game_movement(args.archive, cohort)
    movement_transfer = build_movement_transfer(roster, game_movement)
    roster = roster.merge(game_movement, on=["draft_year", "nfl_id", "combine_position"], how="left")

    attempts.to_csv(args.out_dir / "combine_attempt_metrics.csv", index=False)
    roster.to_csv(args.out_dir / "scanner_profiles.csv", index=False)
    outcomes.to_csv(args.out_dir / "rookie_outcomes.csv", index=False)
    validation.to_csv(args.out_dir / "heldout_2025_validation.csv", index=False)
    alpha_selection.to_csv(args.out_dir / "alpha_selection.csv", index=False)
    predictions.to_csv(args.out_dir / "heldout_2025_predictions.csv", index=False)
    neighbors.to_csv(args.out_dir / "historical_sensor_comparables.csv", index=False)
    sensor_coverage.to_csv(args.out_dir / "sensor_feature_coverage.csv", index=False)
    game_movement.to_csv(args.out_dir / "rookie_game_movement.csv", index=False)
    game_movement_plays.to_csv(args.out_dir / "rookie_game_movement_plays.csv", index=False)
    movement_transfer.to_csv(args.out_dir / "movement_transfer_results.csv", index=False)

    summary = {
        "combine_cohort_n": int(len(cohort)),
        "combine_by_position": {k: int(v) for k, v in cohort["combine_position"].value_counts().to_dict().items()},
        "combine_by_year_position": {f"{int(y)}_{p}": int(n) for (y, p), n in cohort.groupby(["draft_year", "combine_position"]).size().items()},
        "rookie_outcome_n": {k: int(v) for k, v in outcomes.groupby("combine_position")["nfl_id"].nunique().to_dict().items()},
        "sensor_attempts_n": int(len(attempts)),
        "sensor_model_features": SENSOR,
        "sensor_feature_coverage": sensor_coverage.round(3).to_dict(orient="records"),
        "rookie_outcome_rows": int(len(outcomes)),
        "rookie_game_movement_players": int(game_movement["nfl_id"].nunique()) if not game_movement.empty else 0,
        "rookie_game_movement_pass_plays": int(game_movement["rookie_tracked_pass_plays"].sum()) if not game_movement.empty else 0,
        "movement_transfer": movement_transfer.to_dict(orient="records"),
        "validation": validation.to_dict(orient="records"),
        "limits": [
            "Only three draft classes are available; 2025 is the newest held-out class and is small.",
            "WR score combines route opportunity, target rate, and yards per route within each class; no rookie play rows are scored as zero opportunity.",
            "DB outcome measures rookie defensive role; the supplied play file does not provide broad, direct coverage-quality outcomes for this cohort.",
        ],
    }
    (args.out_dir / "analysis_summary.json").write_text(json.dumps(summary, indent=2))

    if not predictions.empty:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=False, sharey=False)
        for ax, pos in zip(axes, ["WR", "DB"]):
            for model_name, label, color in [
                ("traditional_only", "Traditional", "#5577aa"),
                ("traditional_plus_sensor", "Traditional + sensor", "#d47a38"),
            ]:
                part = predictions[(predictions["combine_position"] == pos) & (predictions["model"] == model_name) & predictions["outcome_observed"]]
                mae = validation.loc[(validation["position"] == pos) & (validation["model"] == model_name), "test_mae"].iloc[0]
                ax.scatter(part["actual_score"], part["predicted_score"], alpha=.8, s=30, label=f"{label} (MAE {mae:.2f})", color=color)
            ax.axline((0, 0), slope=1, linestyle="--", color="#777", linewidth=1)
            ax.set_title(f"{pos}: held-out 2025 class")
            ax.set_xlabel("Observed rookie outcome score")
            ax.set_ylabel("Predicted score")
            ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(args.out_dir / "heldout_scanner_validation.png", dpi=180)
        plt.close(fig)
    if not game_movement.empty:
        transfer_data = roster
        transfer_traits = [
            ("position_braking_rate", "game_braking_rate", "braking", "Braking"),
            ("position_reaccel_rate", "game_reaccel_rate", "reacceleration", "Re-acceleration"),
            ("position_turn_total", "game_turn_total", "turn_total", "Direction change"),
            ("position_path_efficiency", "game_path_efficiency", "path_efficiency", "Path efficiency"),
        ]
        fig, ax = plt.subplots(figsize=(10, 5.8))
        class_colors = {2023: "#5B7FA6", 2024: "#5D9B79", 2025: "#D18A45"}
        ordered = [(pos, trait, title) for pos in ["DB", "WR"] for _, _, trait, title in transfer_traits]
        y_positions = np.arange(len(ordered))[::-1]
        y_labels = []
        for y, (pos, trait, title) in zip(y_positions, ordered):
            subset = movement_transfer[movement_transfer["position"].eq(pos) & movement_transfer["trait"].eq(trait)]
            pooled = subset[subset["draft_year"].eq("all")].iloc[0]
            ax.errorbar(pooled["spearman_r"], y, xerr=[[pooled["spearman_r"] - pooled["bootstrap_95pct_low"]],
                                                        [pooled["bootstrap_95pct_high"] - pooled["spearman_r"]]],
                        fmt="D", color="#22354A", markersize=6, capsize=3, linewidth=1.7, zorder=3)
            for offset, year in zip([-.16, 0, .16], [2023, 2024, 2025]):
                class_row = subset[subset["draft_year"].eq(year)]
                if not class_row.empty and pd.notna(class_row["spearman_r"].iloc[0]):
                    ax.scatter(class_row["spearman_r"].iloc[0], y + offset, s=30, color=class_colors[year], edgecolor="white", linewidth=.5, zorder=4)
            y_labels.append(f"{pos}  |  {title}  (n={int(pooled['n'])})")
        ax.axvline(0, color="#65758B", linestyle="--", linewidth=1)
        ax.set_xlim(-1, 1)
        ax.set_ylim(-.6, len(ordered) - .4)
        ax.set_yticks(y_positions, labels=y_labels)
        ax.tick_params(axis="y", length=0, labelsize=9)
        ax.set_xlabel("Spearman rank association: Combine movement → rookie game movement", labelpad=10)
        fig.suptitle("Combine-to-game movement transfer", x=.01, y=.985, ha="left", fontsize=15)
        from matplotlib.lines import Line2D
        legend = [Line2D([0], [0], marker="o", color="none", markerfacecolor=class_colors[y], markeredgecolor="white", label=str(y), markersize=7) for y in [2023, 2024, 2025]]
        legend.append(Line2D([0], [0], marker="D", color="#22354A", markerfacecolor="#22354A", label="Class-adjusted estimate + 95% interval", markersize=6))
        fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.5, .925), ncol=4, frameon=False, fontsize=8)
        fig.text(.01, .015, "Pooled estimates use class-stratified Fisher-z weights. Intervals resample players within each draft class.", fontsize=8, color="#536273")
        fig.tight_layout(rect=[0, .04, 1, .88])
        fig.savefig(args.out_dir / "movement_transfer.png", dpi=180)
        plt.close(fig)

        fig, axes = plt.subplots(2, 4, figsize=(16, 7), sharex="col")
        for row, pos in enumerate(["WR", "DB"]):
            for col, (combine_col, game_col, trait, title) in enumerate(transfer_traits):
                ax = axes[row, col]
                subset = transfer_data[transfer_data["combine_position"].eq(pos)].dropna(subset=[combine_col, game_col])
                for year, year_data in subset.groupby("draft_year"):
                    ax.scatter(year_data[combine_col], year_data[game_col], s=20, alpha=.75, color=class_colors[int(year)], label=str(int(year)))
                result = movement_transfer[(movement_transfer["position"].eq(pos)) & (movement_transfer["draft_year"].eq("all")) & (movement_transfer["trait"].eq(trait))]
                rho = result["spearman_r"].iloc[0] if not result.empty else np.nan
                ax.set_title(f"{pos} {title} (rho {rho:.2f})" if pd.notna(rho) else f"{pos} {title}")
                ax.set_xlabel("Combine within-drill score")
                if col == 0:
                    ax.set_ylabel("Rookie game-tracking median")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, title="Draft class", loc="upper center", ncol=3, frameon=False)
        fig.tight_layout(rect=[0, 0, 1, .93])
        fig.savefig(args.out_dir / "movement_transfer_scatter.png", dpi=180)
        plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
