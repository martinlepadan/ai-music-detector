"""Train/val/test splits by group (artist, prompt), computed once and written to data/processed/.

A split file is never overwritten: results stay comparable across the whole project. To recompute one on
purpose, delete the file by hand.
"""

from pathlib import Path

import numpy as np
import polars as pl

from ai_music_detector.paths import PROCESSED_DIR, SONICS_DIR, SUNO_DIR

# AI source -> (split table, audio root, filter) of our audio of that source, for `split_paths`
AI_AUDIO = {
    "suno_v3_5": ("sonics.csv", SONICS_DIR, ("algorithm", "chirp-v3.5")),
    "udio_v120": ("sonics.csv", SONICS_DIR, ("algorithm", "udio-120s")),
    "suno_v5": ("suno_hf.csv", SUNO_DIR, ("version", "v5")),
}


def group_split(
    tracks: pl.DataFrame, group: str, fractions: tuple[float, float, float] = (0.8, 0.1, 0.1), seed: int = 0
) -> pl.DataFrame:
    """`tracks` with a `split` column (train/val/test) such that all tracks of a group share the same split.

    Groups are shuffled, then cut where the cumulated number of tracks crosses the fractions, so the
    proportions hold in tracks, not in groups.
    """
    sizes = tracks.group_by(group).len().sort(group)
    order = np.random.default_rng(seed).permutation(sizes.height)
    sizes = sizes[order]
    # share of tracks in the groups strictly before each one: a group lands where it starts
    start = (sizes["len"].cum_sum() - sizes["len"]) / tracks.height
    train_end = fractions[0]
    val_end = fractions[0] + fractions[1]
    sizes = sizes.with_columns(
        split=pl.when(start < train_end)
        .then(pl.lit("train"))
        .when(start < val_end)
        .then(pl.lit("val"))
        .otherwise(pl.lit("test"))
    )
    return tracks.join(sizes.select(group, "split"), on=group, how="left")


def write_split(tracks: pl.DataFrame, path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"{path} is already fixed; delete it by hand to recompute the split")
    path.parent.mkdir(parents=True, exist_ok=True)
    tracks.write_csv(path)


def split_paths(
    table: str,
    root: Path,
    split: str,
    where: tuple[str, str] | None = None,
    n_tracks: int | None = None,
) -> list[Path]:
    """Paths under `root` of the tracks of `split` in data/processed/`table`, sorted, optionally only those whose
    `where` = (column, value), and only the first `n_tracks`. Tracks under 29 s are left out when the table has a
    duration (a few FMA files are shorter, or empty)."""
    tracks = pl.read_csv(PROCESSED_DIR / table).filter(pl.col("split") == split)
    if where is not None:
        tracks = tracks.filter(pl.col(where[0]) == where[1])
    if "duration" in tracks.columns:
        tracks = tracks.filter(pl.col("duration") >= 29)
    tracks = tracks.sort("path")
    if n_tracks is not None:
        tracks = tracks.head(n_tracks)
    return [root / p for p in tracks["path"]]
