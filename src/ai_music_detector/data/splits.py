"""Train/val/test splits by group (artist, prompt), computed once and written to data/processed/.

A split file is never overwritten: results stay comparable across the whole project. To recompute one on
purpose, delete the file by hand.
"""

from pathlib import Path

import numpy as np
import polars as pl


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
