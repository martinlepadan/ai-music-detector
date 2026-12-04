import sys
from pathlib import Path

import torch

from ai_music_detector.attacks.speed import change_speed, continuous_factors, pitch_shift
from ai_music_detector.data.authors import BANDS, load_authors_model
from ai_music_detector.data.splits import AI_AUDIO, split_paths
from ai_music_detector.dsp.audio import load_audio, mix_to_mono
from ai_music_detector.dsp.fakeprint import average_spectrum_db, crop_band, fakeprint
from ai_music_detector.metrics import bootstrap_ci, precision_recall_f1, roc_auc
from ai_music_detector.models.cnn import SpectrogramCNN
from ai_music_detector.models.linear import LinearDetector, preprocess
from ai_music_detector.models.robust import RobustDetector, log_band
from ai_music_detector.paths import CHECKPOINTS_DIR, CLIPS_DIR, FAKEPRINTS_DIR, FMA_DIR
from ai_music_detector.train import predict_tracks


def test_paths(ai_source: str) -> tuple[list[Path], torch.Tensor]:
    table, root, where = AI_AUDIO[ai_source]
    ai_paths = split_paths(table, root, "test", where)
    human_paths = split_paths("fma_small.csv", FMA_DIR, "test", n_tracks=len(ai_paths))

    labels = torch.cat([torch.ones(len(ai_paths)), torch.zeros(len(human_paths))])

    return ai_paths + human_paths, labels


def manipulate(waveform: torch.Tensor, sample_rate: int, kind: str, factor: float) -> torch.Tensor:

    if kind == "speed":
        return change_speed(waveform, factor)

    if kind == "pitch":
        return pitch_shift(waveform, sample_rate, factor)

    return waveform


def fingerprints(ai_source: str, paths: list[Path], sample_rate: int, kind: str, factors: torch.Tensor) -> torch.Tensor:
    cache = FAKEPRINTS_DIR / f"{ai_source}_{kind}.pt"

    if cache.exists():
        return torch.load(cache)

    fakeprints = []
    min_db = -50 if sample_rate == 16_000 else None
    for i, path in enumerate(paths):
        waveform = load_audio(path, sample_rate).mean(dim=0)[: sample_rate * 30]
        waveform = manipulate(waveform, sample_rate, kind, factors[i].item())
        fakeprints.append(fakeprint(average_spectrum_db(waveform, min_db=min_db)))

    stacked_fakeprints = torch.stack(fakeprints)
    FAKEPRINTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(stacked_fakeprints, cache)

    return stacked_fakeprints


def fingerprint_detectors(ai_source: str, n_linear: int, n_robust: int) -> dict:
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


def fingerprint_scores(ai_source: str, prints: torch.Tensor) -> dict[str, torch.Tensor]:
    sample_rate = 16000 if "16000" in BANDS[ai_source][0] else 44100
    scores = {}
    robust_fakeprints = preprocess(log_band(prints, sample_rate, BANDS[ai_source][1], BANDS[ai_source][2]))
    linear_fakeprints = preprocess(crop_band(prints, sample_rate, BANDS[ai_source][1], BANDS[ai_source][2]))
    models = fingerprint_detectors(ai_source, linear_fakeprints.shape[1], robust_fakeprints.shape[1])

    for name, (model, kind) in models.items():
        if kind == "linear":
            model.eval()
            with torch.no_grad():
                logits = model(linear_fakeprints)
        else:
            model.eval()
            with torch.no_grad():
                logits, _ = model(robust_fakeprints)
        scores[name] = torch.sigmoid(logits)
    return scores


def cnn_scores(ai_source: str, kind: str, factors: torch.Tensor, device: str) -> torch.Tensor:
    human_source = BANDS[ai_source][0]
    probs = []

    model = SpectrogramCNN().to(device)
    model.load_state_dict(torch.load(CHECKPOINTS_DIR / f"cnn_{ai_source}.pt", map_location="cpu", weights_only=True))
    ai_dataset = torch.load(CLIPS_DIR / f"{ai_source}_test.pt")
    human_dataset = torch.load(CLIPS_DIR / f"{human_source}_test.pt")[: len(ai_dataset)]
    dataset = torch.cat([ai_dataset, human_dataset])

    for i in range(len(dataset)):
        clip = manipulate(mix_to_mono(dataset[i].float() / 32767), 44100, kind, factors[i].item())
        prob = predict_tracks(model, (clip * 32767).repeat(2, 1).unsqueeze(0), BANDS[ai_source][2], device)
        probs.append(prob)

    return torch.cat(probs)


def f1(scores: torch.Tensor, labels: torch.Tensor) -> float:
    return precision_recall_f1(scores, labels)[2]


def precision(scores: torch.Tensor, labels: torch.Tensor) -> float:
    return precision_recall_f1(scores, labels)[0]


METRICS = {"AUC": roc_auc, "F1": f1, "Prec.": precision}


def main(device: str = "cuda") -> None:
    for ai_source in AI_AUDIO:
        paths, labels = test_paths(ai_source)
        sample_rate = 16000 if "16000" in BANDS[ai_source][0] else 44100
        factors = continuous_factors(len(paths), generator=torch.Generator().manual_seed(0))

        for kind in ("clean", "speed", "pitch"):
            prints = fingerprints(ai_source, paths, sample_rate, kind, factors)
            scores = fingerprint_scores(ai_source, prints)
            scores["cnn"] = cnn_scores(ai_source, kind, factors, device)

            for detector, probs in scores.items():
                line = f"{ai_source:<10} {kind:<6} {detector:<22}"
                for name, metric in METRICS.items():
                    low, high = bootstrap_ci(probs, labels, metric, generator=torch.Generator().manual_seed(0))
                    line += f"  {name} {metric(probs, labels):.3f} [{low:.3f}, {high:.3f}]"
                print(line)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "cuda")
