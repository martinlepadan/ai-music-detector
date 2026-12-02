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
from torch.utils.data import TensorDataset

from ai_music_detector.dsp.fakeprint import crop_band
from ai_music_detector.models.linear import FakeprintDataset, preprocess
from ai_music_detector.models.robust import RobustDetector, factor_to_lag, log_band
from ai_music_detector.paths import AUTHORS_REPO

AUTHORS_REPO_URL = "https://github.com/thomas0barand/robust-deepfake-detector.git"
AUTHORS_COMMIT = "c4aa1df01a183f59fa98fcc085fb1cddafb6e5a3"
AUTHORS_DATA = AUTHORS_REPO / "data"

# AI source -> (human source at the same sample rate, fmin, fmax in Hz of the band the detectors look at)
BANDS = {
    "suno_v3_5": ("human_16000", 1000, 7000),
    "udio_v120": ("human_16000", 1000, 7000),
    "suno_v5": ("human_44100", 5000, 16000),
}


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


def load_ai_vs_human(
    ai_source: str, split: str, kind: str = "noattack", root: Path = AUTHORS_DATA
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Fakeprints of `ai_source` (label 1.) then of its human counterpart in BANDS (label 0.).

    Returns full-spectrum fakeprints (N, 8193), labels (N,), attack factors (N,) and the sample rate.
    """
    human_source = BANDS[ai_source][0]
    ai_fakeprints, ai_factors, ai_rate = load_authors_fakeprints(ai_source, split, kind, root)
    human_fakeprints, human_factors, human_rate = load_authors_fakeprints(human_source, split, kind, root)
    if ai_rate != human_rate:
        raise ValueError(f"{ai_source} is at {ai_rate} Hz but {human_source} at {human_rate} Hz")

    labels = torch.cat([torch.ones(len(ai_fakeprints)), torch.zeros(len(human_fakeprints))])
    return (
        torch.cat([ai_fakeprints, human_fakeprints]),
        labels,
        torch.cat([ai_factors, human_factors]),
        ai_rate,
    )


def linear_dataset(
    ai_source: str, split: str, kind: str = "noattack", filter_factor: tuple[float, float] | None = None
) -> FakeprintDataset:
    """Preprocessed `kind` fakeprints of `ai_source` (label 1.) and of its human counterpart (label 0.),
    cropped to the band of `BANDS`, keeping only the attack factors strictly inside `filter_factor` if given."""
    _, fmin, fmax = BANDS[ai_source]
    fakeprints, labels, factors, sample_rate = load_ai_vs_human(ai_source, split, kind)
    if filter_factor:
        mask = (factors > filter_factor[0]) & (factors < filter_factor[1])
        fakeprints, labels = fakeprints[mask], labels[mask]
    return FakeprintDataset(preprocess(crop_band(fakeprints, sample_rate, fmin, fmax)), labels)


def robust_dataset(
    ai_source: str, split: str, kind: str = "noattack", filter_factor: tuple[float, float] | None = None
) -> TensorDataset:
    """(fakeprints, labels, lags) of the `kind` fakeprints of `ai_source` and its human counterpart,
    on the log-frequency axis of the band of `BANDS`, preprocessed, filtered as in `linear_dataset`."""
    _, fmin, fmax = BANDS[ai_source]
    fakeprints, labels, factors, sample_rate = load_ai_vs_human(ai_source, split, kind)
    if filter_factor:
        mask = (factors > filter_factor[0]) & (factors < filter_factor[1])
        fakeprints, labels, factors = fakeprints[mask], labels[mask], factors[mask]
    fakeprints = preprocess(log_band(fakeprints, sample_rate, fmin, fmax))
    return TensorDataset(fakeprints, labels, factor_to_lag(factors, fakeprints.shape[1]))


def load_authors_model(ai_source: str, n_bins: int, kind: str = "noattack") -> RobustDetector:
    """The authors' robust detector of `ai_source` trained on `kind`, in our RobustDetector."""
    checkpoint = AUTHORS_REPO / "checkpoints" / ai_source / kind / "robustdetector-log_stft-use_conv-lamb=0.1.ckpt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    model = RobustDetector(n_bins)
    with torch.no_grad():
        model.weight.copy_(state["linear_proj.weights"][0])
        model.bias.copy_(state["linear_proj.bias"])
    return model


if __name__ == "__main__":
    fetch_authors_data()
