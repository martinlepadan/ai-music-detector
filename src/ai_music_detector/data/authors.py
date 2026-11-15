"""The fakeprints and checkpoints published by Dugelay et al. (ISMIR 2026), license CC BY-NC 4.0.

Layout: <root>/<source>/<split>/<kind>/fakeprints_NN.npz,
with source in human_16000, human_44100, suno_v3_5, udio_v120 (16 kHz) or suno_v5 (44.1 kHz), split in
train/test, and kind in noattack/attack for train, noattack/resample/pitch_shift for test.
Each file holds 500 full-spectrum fakeprints (n_fft = 16384). The files carry no track or artist ids,
so we keep the authors' train/test split as is.

`uv run python -m ai_music_detector.data.authors` clones the data (about 3.5 GB, needs git).
"""

import subprocess
from pathlib import Path

import numpy as np
import torch

from ai_music_detector.paths import AUTHORS_REPO

AUTHORS_REPO_URL = "https://github.com/thomas0barand/robust-deepfake-detector.git"
AUTHORS_COMMIT = "c4aa1df01a183f59fa98fcc085fb1cddafb6e5a3"
AUTHORS_DATA = AUTHORS_REPO / "data"


def fetch_authors_data(dest: Path = AUTHORS_REPO) -> None:
    """Clone only the data/ and checkpoints/ folders of the authors' repo at AUTHORS_COMMIT into `dest`.

    Does nothing if `dest` is already at that commit, so it can be run again safely.
    """
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        # blob:none + sparse: fetch the history without file contents, then only the files of the two folders
        subprocess.run(
            ["git", "clone", "--filter=blob:none", "--sparse", "--no-checkout", AUTHORS_REPO_URL, str(dest)],
            check=True,
        )
    elif _head(dest) == AUTHORS_COMMIT:
        print(f"{dest} already at {AUTHORS_COMMIT[:7]}")
        return

    subprocess.run(["git", "-C", str(dest), "sparse-checkout", "set", "data", "checkpoints"], check=True)
    subprocess.run(["git", "-C", str(dest), "checkout", "--detach", AUTHORS_COMMIT], check=True)


def _head(repo: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()


def load_authors_fakeprints(
    source: str, split: str, kind: str, root: Path = AUTHORS_DATA
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Fakeprints (N, 8193), attack factors (N,) and sample rate of one source / split / kind.

    Fakeprints containing NaN or inf (a few human_16000 tracks) are dropped.
    """
    paths = sorted((root / source / split / kind).glob("*.npz"))
    if not paths:
        raise FileNotFoundError(
            f"no fakeprints in {root / source / split / kind}, run ai_music_detector.data.authors first"
        )

    fakeprints, factors, rates = [], [], set()
    for path in paths:
        with np.load(path) as npz:
            fakeprints.append(npz["stft"])
            factors.append(npz["attack_factors"])
            rates.add(int(npz["sampling_rate"]))
    if len(rates) != 1:
        raise ValueError(f"{root / source / split / kind} mixes sample rates {rates}")

    fakeprints = torch.from_numpy(np.concatenate(fakeprints))
    factors = torch.from_numpy(np.concatenate(factors)).float()
    finite = fakeprints.isfinite().all(dim=1)
    return fakeprints[finite], factors[finite], rates.pop()


if __name__ == "__main__":
    fetch_authors_data()
