"""Did the fingerprint detectors learn "low bit rate MP3 = AI" too? Their 16 kHz training data (the authors'
fingerprints) pairs SONICS-like AI with humans whose codec we do not know.

Fingerprints of our FMA test humans read at 16 kHz, as they are and through MP3 round trips like the SONICS files,
then scored by the linear and robust detectors trained on the authors' fingerprints, and by the authors' own robust
checkpoints. The AI side is our SONICS test tracks.

uv run python scripts/controls/control_authors_codec.py
"""

from pathlib import Path

import torch

from ai_music_detector.data.authors import BANDS, load_authors_model
from ai_music_detector.data.splits import AI_AUDIO, split_paths
from ai_music_detector.dsp.audio import load_audio
from ai_music_detector.dsp.fakeprint import average_spectrum_db, crop_band, fakeprint
from ai_music_detector.dsp.mp3 import mp3_roundtrip
from ai_music_detector.metrics import roc_auc
from ai_music_detector.models.linear import LinearDetector, preprocess
from ai_music_detector.models.robust import RobustDetector, log_band
from ai_music_detector.paths import CHECKPOINTS_DIR, FMA_DIR

SAMPLE_RATE = 16_000
HUMAN_CODECS = {"as FMA files": [], "MP3 32": [32], "MP3 40": [40], "MP3 32 then 40": [32, 40]}


def fakeprints(paths: list[Path], kbps: list[int]) -> torch.Tensor:
    """Fingerprints (N, 8193) of the first 30 s of each track, mono at 16 kHz, after the MP3 round trips `kbps`."""
    prints = []
    for path in paths:
        waveform = load_audio(path, SAMPLE_RATE).mean(dim=0)[: 30 * SAMPLE_RATE]
        for rate in kbps:
            waveform = mp3_roundtrip(waveform, SAMPLE_RATE, rate)
        # the authors raise the floor to -50 dB at 16 kHz (scripts/controls/compare_fakeprints.py)
        prints.append(fakeprint(average_spectrum_db(waveform, min_db=-50)))
    return torch.stack(prints)


def detectors(ai_source: str, n_linear: int, n_robust: int) -> dict:
    """name -> (model, input kind), the models scoring logits from preprocessed fingerprints."""
    models = {}
    for kind in ("noattack", "attack"):
        linear = LinearDetector(n_linear)
        linear.load_state_dict(
            torch.load(CHECKPOINTS_DIR / f"linear_{ai_source}_{kind}.pt", map_location="cpu", weights_only=True)
        )
        robust = RobustDetector(n_robust)
        robust.load_state_dict(
            torch.load(CHECKPOINTS_DIR / f"robust_{ai_source}_{kind}.pt", map_location="cpu", weights_only=True)
        )
        models[f"linear {kind}"] = (linear, "linear")
        models[f"robust {kind}"] = (robust, "robust")
        models[f"authors robust {kind}"] = (load_authors_model(ai_source, n_robust, kind), "robust")
    return models


def main() -> None:
    for ai_source in ("suno_v3_5", "udio_v120"):
        _, fmin, fmax = BANDS[ai_source]
        table, root, where = AI_AUDIO[ai_source]
        ai_paths = split_paths(table, root, "test", where)
        human_paths = split_paths("fma_small.csv", FMA_DIR, "test", n_tracks=len(ai_paths))

        inputs = {"AI": fakeprints(ai_paths, [])}
        inputs |= {codec: fakeprints(human_paths, kbps) for codec, kbps in HUMAN_CODECS.items()}
        linear_inputs = {name: preprocess(crop_band(fp, SAMPLE_RATE, fmin, fmax)) for name, fp in inputs.items()}
        robust_inputs = {name: preprocess(log_band(fp, SAMPLE_RATE, fmin, fmax)) for name, fp in inputs.items()}
        n_linear, n_robust = linear_inputs["AI"].shape[1], robust_inputs["AI"].shape[1]

        print(f"\n{ai_source}: {len(ai_paths)} AI and {len(human_paths)} human test tracks; % of humans flagged (AUC)")
        print(f"{'detector':<24}{'AI flagged':>11}" + "".join(f"{codec:>20}" for codec in HUMAN_CODECS))
        for name, (model, kind) in detectors(ai_source, n_linear, n_robust).items():
            model.eval()
            features = linear_inputs if kind == "linear" else robust_inputs
            with torch.no_grad():
                probs = {}
                for condition, x in features.items():
                    logits = model(x)
                    probs[condition] = torch.sigmoid(logits[0] if kind == "robust" else logits)
            line = f"{name:<24}{(probs['AI'] > 0.5).float().mean():>11.1%}"
            for codec in HUMAN_CODECS:
                scores = torch.cat([probs["AI"], probs[codec]])
                labels = torch.cat([torch.ones(len(probs["AI"])), torch.zeros(len(probs[codec]))])
                line += f"{(probs[codec] > 0.5).float().mean():>11.1%} ({roc_auc(scores, labels):.3f})"
            print(line)


if __name__ == "__main__":
    main()
