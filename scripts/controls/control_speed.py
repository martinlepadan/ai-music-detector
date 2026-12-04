import sys

import torch

from ai_music_detector.attacks.speed import change_speed, continuous_factors
from ai_music_detector.data.authors import load_authors_model
from ai_music_detector.data.splits import split_paths
from ai_music_detector.dsp.audio import load_audio
from ai_music_detector.dsp.fakeprint import average_spectrum_db, fakeprint
from ai_music_detector.models.linear import preprocess
from ai_music_detector.models.robust import RobustDetector, estimate_factor, log_band
from ai_music_detector.paths import CHECKPOINTS_DIR, FMA_DIR, SUNO_DIR

SAMPLE_RATE = 44_100


def sped_up_fakeprints(paths: list, factors: torch.Tensor) -> torch.Tensor:
    """Preprocessed log-frequency fakeprints (N, 3222) of the first 30 s of each track, mono, sped up."""
    fakeprints = []
    for path, factor in zip(paths, factors.tolist(), strict=True):
        waveform = load_audio(path, SAMPLE_RATE).mean(dim=0)[: 30 * SAMPLE_RATE]
        fakeprints.append(fakeprint(average_spectrum_db(change_speed(waveform, factor))))
    return preprocess(log_band(torch.stack(fakeprints), SAMPLE_RATE, 5000, 16000))


def main(n_tracks: int) -> None:
    sources = {
        "Suno v5": split_paths("suno_hf.csv", SUNO_DIR, "test", ("version", "v5"), n_tracks),
        "FMA": split_paths("fma_small.csv", FMA_DIR, "test", n_tracks=n_tracks),
    }
    ours = RobustDetector(3222)
    ours.load_state_dict(
        torch.load(CHECKPOINTS_DIR / "robust_suno_v5_attack.pt", map_location="cpu", weights_only=True)
    )
    models = {"authors": load_authors_model("suno_v5", 3222, "attack"), "ours": ours}
    generator = torch.Generator().manual_seed(0)

    for source, paths in sources.items():
        factors = continuous_factors(len(paths), generator=generator)
        inputs = sped_up_fakeprints(paths, factors)
        print(f"\n{source}: {len(paths)} tracks")
        print(f"{'applied':>8s}" + "".join(f" {name + ' est.':>13s} {name + ' P(AI)':>13s}" for name in models))
        results = {}
        for name, model in models.items():
            with torch.no_grad():
                logits, cross_corr = model.eval()(inputs)
            results[name] = (estimate_factor(cross_corr), torch.sigmoid(logits))
        for i, factor in enumerate(factors.tolist()):
            line = f"{factor:8.4f}"
            for estimated, probs in results.values():
                line += f" {estimated[i].item():13.4f} {probs[i].item():13.3f}"
            print(line)
        for name, (estimated, probs) in results.items():
            error = estimated - factors
            print(
                f"{name:>8s}: estimated - applied, median {error.median().item():+.4f}, "
                f"max |.| {error.abs().max().item():.4f}; P(AI) > 0.5 for {(probs > 0.5).float().mean().item():.0%}"
            )


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20)
