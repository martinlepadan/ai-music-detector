from pathlib import Path

import polars as pl
import pytest

from ai_music_detector.data import splits
from ai_music_detector.data.sonics import choose_tracks
from ai_music_detector.data.splits import group_split, split_paths, write_split
from ai_music_detector.paths import PROCESSED_DIR


def tracks_by_artist(n_artists: int = 200) -> pl.DataFrame:
    # artist k has 1 + k % 7 tracks
    rows = [(f"t{k}_{i}", k) for k in range(n_artists) for i in range(1 + k % 7)]
    return pl.DataFrame(rows, schema=["track", "artist"], orient="row")


def test_group_split_never_cuts_a_group():
    split = group_split(tracks_by_artist(), "artist")
    assert split.group_by("artist").agg(pl.col("split").n_unique())["split"].max() == 1


def test_group_split_keeps_every_track_and_the_proportions():
    tracks = tracks_by_artist()
    split = group_split(tracks, "artist")
    assert split.height == tracks.height
    shares = split["split"].value_counts(normalize=True).sort("split")
    assert dict(zip(shares["split"], shares["proportion"], strict=True)) == pytest.approx(
        {"test": 0.1, "train": 0.8, "val": 0.1}, abs=0.02
    )


def test_group_split_depends_only_on_the_seed():
    tracks = tracks_by_artist()
    shuffled = tracks.sample(fraction=1.0, shuffle=True, seed=3)
    a = group_split(tracks, "artist").sort("track")
    b = group_split(shuffled, "artist").sort("track")
    assert a.equals(b)
    assert not a.equals(group_split(tracks, "artist", seed=1).sort("track"))


def test_write_split_refuses_to_overwrite(tmp_path):
    path = tmp_path / "split.csv"
    write_split(pl.DataFrame({"track": ["a"], "split": ["train"]}), path)
    with pytest.raises(FileExistsError):
        write_split(pl.DataFrame({"track": ["b"], "split": ["test"]}), path)
    assert pl.read_csv(path)["track"].to_list() == ["a"]


def test_choose_tracks_takes_whole_prompts_and_is_stable():
    songs = pl.DataFrame(
        {
            "id": [i // 2 for i in range(400)] * 2,
            "algorithm": ["chirp-v3.5"] * 400 + ["udio-120s"] * 400,
            "filename": [f"f{i}" for i in range(800)],
        }
    )
    few = choose_tracks(songs, 10)
    more = choose_tracks(songs, 30)
    assert few.group_by("algorithm").len()["len"].to_list() == [10, 10]
    assert set(few["filename"]) <= set(more["filename"])
    counts = few.group_by("algorithm", "id").len()["len"]
    assert (counts == 2).all()


def test_split_paths_filters_sorts_and_drops_short_tracks(tmp_path, monkeypatch):
    monkeypatch.setattr(splits, "PROCESSED_DIR", tmp_path)
    pl.DataFrame(
        {
            "path": ["c.mp3", "a.mp3", "b.mp3", "short.mp3", "d.mp3"],
            "split": ["test", "test", "test", "test", "train"],
            "genre": ["rock", "rock", "jazz", "rock", "rock"],
            "duration": [30.0, 30.0, 30.0, 12.0, 30.0],
        }
    ).write_csv(tmp_path / "tracks.csv")
    root = Path("/audio")
    assert split_paths("tracks.csv", root, "test") == [root / "a.mp3", root / "b.mp3", root / "c.mp3"]
    assert split_paths("tracks.csv", root, "test", ("genre", "rock")) == [root / "a.mp3", root / "c.mp3"]
    assert split_paths("tracks.csv", root, "test", n_tracks=1) == [root / "a.mp3"]
    assert split_paths("tracks.csv", root, "train") == [root / "d.mp3"]


@pytest.mark.parametrize(
    ("name", "group"), [("fma_small.csv", "artist_id"), ("sonics.csv", "id"), ("suno_hf.csv", "tags")]
)
def test_fixed_splits_keep_groups_together(name, group):
    path = PROCESSED_DIR / name
    if not path.exists():
        pytest.skip(f"{name} not made yet")
    split = pl.read_csv(path)
    assert split.group_by(group).agg(pl.col("split").n_unique())["split"].max() == 1
    assert set(split["split"]) == {"train", "val", "test"}
