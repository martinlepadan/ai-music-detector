"""The first 10 s of every track the CNN sees, cached as int16 in data/interim/clips/{name}_{split}.pt.

Names follow the authors' sources, so that BANDS[source][0] names the human cache that goes with a source. Suno v5
and its humans (human_44100) are read at 44.1 kHz. Existing caches are kept.

The SONICS files are low bit rate MP3 (16 kHz mono, ~37 kbit/s), FMA files are not: a CNN trained on them as they are
learns "low bit rate MP3 = AI" (scripts/controls/control_shortcuts.py). So both classes go through the same encoder:
- SONICS AI: their own MP3, then one MP3 round trip at 16 kHz mono, 32 or 40 kbit/s at random;
- their humans (human_16000), as many as the larger SONICS source: a first round trip at 32 or 40 kbit/s, standing
  for the SONICS encoder, then the same last round trip as the AI.
What is left between the classes is the first encoder (SONICS' own against ours).

uv run python scripts/cache_clips.py
"""

import time

import torch

from ai_music_detector.data.clips import cache_clips
from ai_music_detector.data.splits import AI_AUDIO, split_paths
from ai_music_detector.dsp.mp3 import load_mp3_clip
from ai_music_detector.paths import CLIPS_DIR, FMA_DIR

# SONICS only exists at 16 kHz: its sources and their humans are read through 16 kHz
THROUGH_RATES = {"suno_v3_5": 16_000, "udio_v120": 16_000, "suno_v5": 44_100}
HUMANS = {"human_16000": ("suno_v3_5", "udio_v120"), "human_44100": ("suno_v5",)}
CHUNK = 100


def mp3_clips(paths: list, n_passes: int, generator: torch.Generator) -> torch.Tensor:
    """Clips through `n_passes` MP3 round trips, each at 32 or 40 kbit/s drawn at random."""
    clips = []
    for path in paths:
        kbps = [(32, 40)[i] for i in torch.randint(2, (n_passes,), generator=generator).tolist()]
        clips.append((load_mp3_clip(path, kbps) * 32767).round().clamp(-32768, 32767).to(torch.int16))
    return torch.stack(clips)


def save_cache(name: str, split: str, paths: list, through_rate: int) -> None:
    path = CLIPS_DIR / f"{name}_{split}.pt"
    if path.exists():
        return
    start = time.time()
    if name == "human_16000":
        clips = mp3_clips(paths, 2, torch.Generator().manual_seed(0))
    elif through_rate == 16_000:
        clips = mp3_clips(paths, 1, torch.Generator().manual_seed(1))
    else:
        clips = torch.cat([cache_clips(paths[i : i + CHUNK], through_rate) for i in range(0, len(paths), CHUNK)])
    torch.save(clips, path)
    print(f"{path.name}: {tuple(clips.shape)} in {time.time() - start:.0f} s")


def main() -> None:
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        counts = {}
        for name, (table, root, where) in AI_AUDIO.items():
            paths = split_paths(table, root, split, where)
            counts[name] = len(paths)
            save_cache(name, split, paths, THROUGH_RATES[name])
        for name, sources in HUMANS.items():
            n_humans = max(counts[source] for source in sources)
            through_rate = THROUGH_RATES[sources[0]]
            save_cache(name, split, split_paths("fma_small.csv", FMA_DIR, split, n_tracks=n_humans), through_rate)


if __name__ == "__main__":
    main()
