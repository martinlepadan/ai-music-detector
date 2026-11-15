"""A subset of SONICS (Rahman et al., ICLR 2025): Suno v3.5 and Udio (120 s) songs, license CC BY-NC 4.0.

The dataset is 32 GB of zips on Hugging Face; we read the zips remotely and only keep the chosen MP3s.
Suno and Udio each render a prompt (`id`) twice, so a prompt is never cut between two splits. The split
shipped with SONICS does not respect that (470 prompts are in two of its splits): we make our own.

`uv run python -m ai_music_detector.data.sonics` downloads the subset and fixes the split.
"""

import zipfile
from pathlib import Path

import numpy as np
import polars as pl
from huggingface_hub import HfFileSystem

from ai_music_detector.data.splits import group_split, write_split
from ai_music_detector.paths import PROCESSED_DIR, SONICS_DIR

SONICS_REPO = "datasets/awsaf49/sonics"
SONICS_REVISION = "3788dca9f9f11ad92e9097ef4b58eee247661e7f"
ALGORITHMS = ("chirp-v3.5", "udio-120s")
COLUMNS = ["id", "algorithm", "filename", "duration", "bit_rate", "style", "genre", "mood", "no_vocal", "split"]


def choose_tracks(fake_songs: pl.DataFrame, n_tracks: int, seed: int = 0) -> pl.DataFrame:
    """About `n_tracks` songs per algorithm of ALGORITHMS, taken whole prompts at a time in a random order.

    The order only depends on `seed`, so asking for more tracks later keeps the tracks already chosen.
    """
    chosen = []
    for algorithm in ALGORITHMS:
        songs = fake_songs.filter(pl.col("algorithm") == algorithm)
        prompts = songs.group_by("id").len().sort("id")
        prompts = prompts[np.random.default_rng(seed).permutation(prompts.height)]
        before = prompts["len"].cum_sum() - prompts["len"]
        kept = prompts.filter(before < n_tracks)["id"]
        chosen.append(songs.filter(pl.col("id").is_in(kept.implode())))
    return pl.concat(chosen)


def fetch_sonics(dest: Path = SONICS_DIR, n_tracks: int = 1000, seed: int = 0) -> None:
    """Download fake_songs.csv and the MP3s of `choose_tracks` into dest/<algorithm>/<filename>.mp3,
    plus dest/metadata.csv. Files already there are kept."""
    fs = HfFileSystem()
    root = f"{SONICS_REPO}@{SONICS_REVISION}"
    dest.mkdir(parents=True, exist_ok=True)
    catalog = dest / "fake_songs.csv"
    if not catalog.exists():
        fs.get_file(f"{root}/fake_songs.csv", str(catalog))

    chosen = choose_tracks(pl.read_csv(catalog), n_tracks, seed)
    chosen.select(COLUMNS).rename({"split": "sonics_split"}).write_csv(dest / "metadata.csv")

    targets = {
        f"fake_songs/{row['filename']}.mp3": dest / row["algorithm"] / f"{row['filename']}.mp3"
        for row in chosen.iter_rows(named=True)
    }
    missing = {name for name, path in targets.items() if not path.exists()}
    for part in sorted(fs.glob(f"{root}/fake_songs/part_*.zip")):
        if not missing:
            break
        with fs.open(part, block_size=1 << 20) as remote, zipfile.ZipFile(remote) as archive:
            found = sorted(missing & set(archive.namelist()))
            for i, name in enumerate(found, 1):
                path = targets[name]
                path.parent.mkdir(exist_ok=True)
                partial = path.with_suffix(".part")
                partial.write_bytes(archive.read(name))
                partial.rename(path)
                missing.discard(name)
                if i % 100 == 0 or i == len(found):
                    print(f"{Path(part).name}: {i}/{len(found)}")
    if missing:
        raise FileNotFoundError(f"{len(missing)} songs are in no zip of {root}, e.g. {sorted(missing)[:3]}")


def make_sonics_split(source: Path = SONICS_DIR, dest: Path = PROCESSED_DIR / "sonics.csv") -> None:
    """Fix the train/val/test split of the downloaded subset, by prompt, with each MP3's path relative to `source`.

    Raises if the split already exists: choose `n_tracks` before running it.
    """
    songs = pl.read_csv(source / "metadata.csv").with_columns(
        path=pl.col("algorithm") + "/" + pl.col("filename") + ".mp3"
    )
    write_split(group_split(songs, "id"), dest)


if __name__ == "__main__":
    fetch_sonics()
    make_sonics_split()
