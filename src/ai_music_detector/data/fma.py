"""FMA small (Defferrard et al., ISMIR 2017): 8,000 clips of 30 s, 8 genres, Creative Commons licenses (per track).

The human music of the project, as in the ISMIR 2026 paper. The split is by artist: an artist's tracks
never end up in two splits, otherwise a detector could learn the artist's production instead of the generator.

`uv run python -m ai_music_detector.data.fma` downloads (7.5 GB) and fixes the split.
"""

import hashlib
import urllib.request
import zipfile
from pathlib import Path

import polars as pl
import soundfile as sf

from ai_music_detector.data.splits import group_split, write_split
from ai_music_detector.paths import FMA_DIR, PROCESSED_DIR

FMA_URL = "https://os.unil.cloud.switch.ch/fma"
ARCHIVES = {
    "fma_metadata.zip": "f0df49ffe5f2a6008d7dc83c6915b31835dfe733",
    "fma_small.zip": "ade154f733639d52e35e32f5593efe5be76c6d70",
}


def fetch_fma(dest: Path = FMA_DIR) -> None:
    """Download, check (SHA-1 from the FMA README) and extract the metadata and fma_small into `dest`.

    Each zip is deleted once extracted. Archives already extracted are skipped.
    """
    dest.mkdir(parents=True, exist_ok=True)
    for name, sha1 in ARCHIVES.items():
        if (dest / name.removesuffix(".zip")).exists():
            continue
        archive = dest / name
        if not archive.exists():
            partial = archive.with_suffix(".part")
            urllib.request.urlretrieve(f"{FMA_URL}/{name}", partial)
            partial.rename(archive)

        digest = hashlib.sha1()
        with archive.open("rb") as f:
            while chunk := f.read(1 << 24):
                digest.update(chunk)
        if digest.hexdigest() != sha1:
            raise ValueError(f"{archive}: SHA-1 {digest.hexdigest()}, expected {sha1}; delete it and download again")

        with zipfile.ZipFile(archive) as z:
            z.extractall(dest)
        archive.unlink()


def small_tracks(root: Path = FMA_DIR) -> pl.DataFrame:
    """The fma_small tracks: track_id, artist_id, genre, path (relative to `root`), duration in seconds."""
    # tracks.csv has a 3-line header: column group (album, artist, set, track...), field, then "track_id"
    with (root / "fma_metadata" / "tracks.csv").open() as f:
        groups, fields = f.readline().rstrip("\n").split(","), f.readline().rstrip("\n").split(",")
    names = ["track_id"] + [f"{g}.{n}" for g, n in zip(groups[1:], fields[1:], strict=True)]
    tracks = (
        pl.read_csv(
            root / "fma_metadata" / "tracks.csv",
            skip_rows=3,
            has_header=False,
            new_columns=names,
            columns=[0, names.index("artist.id"), names.index("set.subset"), names.index("track.genre_top")],
        )
        .filter(pl.col("set.subset") == "small")
        .select(
            "track_id",
            artist_id=pl.col("artist.id"),
            genre=pl.col("track.genre_top"),
            path=pl.format(
                "fma_small/{}/{}.mp3",
                pl.col("track_id").cast(pl.String).str.zfill(6).str.head(3),
                pl.col("track_id").cast(pl.String).str.zfill(6),
            ),
        )
    )
    return tracks.with_columns(duration=pl.Series([_duration(root / path) for path in tracks["path"]]))


def _duration(path: Path) -> float:
    try:
        return sf.info(str(path)).duration
    except sf.LibsndfileError:
        # fma_small ships a few ~1 kB files with no audio (099134, 108925, 133297): kept, with duration 0
        if path.stat().st_size > 10_000:
            raise
        return 0.0


def make_fma_split(root: Path = FMA_DIR, dest: Path = PROCESSED_DIR / "fma_small.csv") -> None:
    """Fix the train/val/test split of fma_small by artist (80/10/10 in tracks). Raises if it already exists."""
    write_split(group_split(small_tracks(root), "artist_id"), dest)


if __name__ == "__main__":
    fetch_fma()
    make_fma_split()
