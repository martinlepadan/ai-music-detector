"""Does the CNN read the generator, or a shortcut of our data? Run on the test clips with the trained CNNs.

- level: humans 7 dB quieter (Suno v3.5 is about 7 dB below FMA), AI 7 dB louder and saturated like many FMA tracks;
- codec (16 kHz sources only): the test clips are cached through the same MP3 encoder for both classes
  (scripts/cache_clips.py); here we undo part of it, for one class at a time. The first CNNs, trained on humans
  without MP3, flagged 73 to 92 % of the MP3 humans as AI.

A CNN that reads the generator should not move much. One that reads a shortcut flags the modified humans as AI, or
lets the modified AI through.

uv run python scripts/controls/control_shortcuts.py
"""

from functools import partial

import torch

from ai_music_detector.data.authors import BANDS
from ai_music_detector.data.clips import cache_clips
from ai_music_detector.data.splits import AI_AUDIO, split_paths
from ai_music_detector.dsp.mp3 import load_mp3_clip
from ai_music_detector.metrics import roc_auc
from ai_music_detector.models.cnn import SpectrogramCNN
from ai_music_detector.paths import CHECKPOINTS_DIR, CLIPS_DIR, FMA_DIR
from ai_music_detector.train import predict_tracks

GAIN_DB = 7


def to_int16(clips: torch.Tensor) -> torch.Tensor:
    return (clips * 32767).round().clamp(-32768, 32767).to(torch.int16)


def with_gain(clips: torch.Tensor, gain_db: float) -> torch.Tensor:
    return to_int16(clips.float() / 32767 * 10 ** (gain_db / 20))


def mp3_humans(n_tracks: int, kbps: list[int]) -> torch.Tensor:
    paths = split_paths("fma_small.csv", FMA_DIR, "test", n_tracks=n_tracks)
    return torch.stack([to_int16(load_mp3_clip(path, kbps)) for path in paths])


def sonics_only(ai_source: str) -> torch.Tensor:
    """The SONICS test clips as their files are, without our MP3 round trip."""
    table, root, where = AI_AUDIO[ai_source]
    return cache_clips(split_paths(table, root, "test", where), 16_000)


def report(name: str, ai_probs: torch.Tensor, human_probs: torch.Tensor) -> None:
    probs = torch.cat([ai_probs, human_probs])
    labels = torch.cat([torch.ones(len(ai_probs)), torch.zeros(len(human_probs))])
    print(
        f"  {name:<28} AUC {roc_auc(probs, labels):.4f}  AI flagged {(ai_probs > 0.5).float().mean():6.1%}  "
        f"humans flagged {(human_probs > 0.5).float().mean():6.1%}  median P(AI) humans {human_probs.median():.3f}"
    )


def main(device: str = "cuda") -> None:
    for ai_source, (human_source, _, cutoff) in BANDS.items():
        model = SpectrogramCNN().to(device)
        model.load_state_dict(
            torch.load(CHECKPOINTS_DIR / f"cnn_{ai_source}.pt", map_location="cpu", weights_only=True)
        )
        ai_clips = torch.load(CLIPS_DIR / f"{ai_source}_test.pt")
        human_clips = torch.load(CLIPS_DIR / f"{human_source}_test.pt")

        score = partial(predict_tracks, model, cutoff_hz=cutoff, device=device)

        ai_probs, human_probs = score(ai_clips), score(human_clips[: len(ai_clips)])
        print(f"{ai_source}: {len(ai_clips)} AI and {len(ai_clips)} human test tracks, cutoff {cutoff} Hz")
        report("clean", ai_probs, human_probs)
        report(f"humans -{GAIN_DB} dB", ai_probs, score(with_gain(human_clips[: len(ai_clips)], -GAIN_DB)))
        report(f"AI +{GAIN_DB} dB, saturated", score(with_gain(ai_clips, GAIN_DB)), human_probs)
        if human_source == "human_16000":
            report("humans without MP3", ai_probs, score(mp3_humans(len(ai_clips), [])))
            report("humans, one MP3 pass (40)", ai_probs, score(mp3_humans(len(ai_clips), [40])))
            for kbps in ([32, 32], [40, 40]):
                report(f"humans MP3 {kbps[0]} then {kbps[1]}", ai_probs, score(mp3_humans(len(ai_clips), kbps)))
            report("AI as SONICS files", score(sonics_only(ai_source)), human_probs)


if __name__ == "__main__":
    main()
