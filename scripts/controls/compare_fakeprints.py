"""Are our fakeprints, computed from audio with fakeprint.py, close to the ones published by the authors?

Same kind of tracks on both sides (FMA, Suno v3.5, Udio, Suno v5), not the same tracks: the authors' files carry
no ids. So we compare the mean fakeprint of each source, then run the linear detectors trained on the
authors' fakeprints (scripts/train_linear.py) on ours.

uv run python scripts/controls/compare_fakeprints.py [n_tracks]
"""

import sys
from pathlib import Path

import torch

from ai_music_detector.data.authors import load_authors_fakeprints
from ai_music_detector.data.splits import split_paths
from ai_music_detector.dsp.audio import load_audio
from ai_music_detector.dsp.fakeprint import average_spectrum_db, crop_band, fakeprint
from ai_music_detector.models.linear import LinearDetector, preprocess
from ai_music_detector.paths import CHECKPOINTS_DIR, FMA_DIR, SONICS_DIR, SUNO_DIR


def our_fakeprints(paths: list[Path], sample_rate: int) -> torch.Tensor:
    """Fakeprints (N, 8193) of the first 30 s of each track, mono, as in the authors' pipeline."""
    # the authors raise the floor to -50 dB at 16 kHz only
    min_db = -50 if sample_rate == 16_000 else None
    fakeprints = []
    for path in paths:
        waveform = load_audio(path, sample_rate).mean(dim=0)[: 30 * sample_rate]
        fakeprints.append(fakeprint(average_spectrum_db(waveform, min_db=min_db)))
    return torch.stack(fakeprints)


def main(n_tracks: int) -> None:
    fma = split_paths("fma_small.csv", FMA_DIR, "test", n_tracks=n_tracks)
    sources = {
        # ours: (paths, sample rate), authors' source, band
        "FMA 44.1 kHz": ((fma, 44_100), "human_44100", (5000, 16000)),
        "FMA 16 kHz": ((fma, 16_000), "human_16000", (1000, 7000)),
        "Suno v5 (HF)": (
            (split_paths("suno_hf.csv", SUNO_DIR, "test", ("version", "v5"), n_tracks), 44_100),
            "suno_v5",
            (5000, 16000),
        ),
        "Suno v3.5 (SONICS)": (
            (split_paths("sonics.csv", SONICS_DIR, "test", ("algorithm", "chirp-v3.5"), n_tracks), 16_000),
            "suno_v3_5",
            (1000, 7000),
        ),
        "Udio 120 (SONICS)": (
            (split_paths("sonics.csv", SONICS_DIR, "test", ("algorithm", "udio-120s"), n_tracks), 16_000),
            "udio_v120",
            (1000, 7000),
        ),
    }
    detectors = {44_100: "linear_suno_v5_noattack.pt", 16_000: "linear_suno_v3_5_noattack.pt"}

    print(f"{'source':20s} {'n':>4s} {'mean ours':>9s} {'authors':>8s} {'corr':>6s} {'P(AI)>0.5':>9s} detector")
    for name, ((paths, sample_rate), authors_source, (fmin, fmax)) in sources.items():
        ours = crop_band(our_fakeprints(paths, sample_rate), sample_rate, fmin, fmax)
        theirs, _, _ = load_authors_fakeprints(authors_source, "test", "noattack")
        theirs = crop_band(theirs, sample_rate, fmin, fmax)
        corr = torch.corrcoef(torch.stack([ours.mean(0), theirs.mean(0)]))[0, 1]

        model = LinearDetector(ours.shape[1])
        model.load_state_dict(
            torch.load(CHECKPOINTS_DIR / detectors[sample_rate], map_location="cpu", weights_only=True)
        )
        with torch.no_grad():
            flagged = (torch.sigmoid(model(preprocess(ours))) > 0.5).float().mean()
        print(
            f"{name:20s} {len(paths):4d} {ours.mean():9.3f} {theirs.mean():8.3f} {corr:6.3f} {flagged:9.1%} "
            f"{detectors[sample_rate]}"
        )


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200)
