"""FMA test tracks passed through open neural codecs: AI-like audio whose decoder we know exactly.

The decoder strides give the expected spectral peaks (cours 02, `peaks.decoder_peak_frequencies`):
Encodec 24 kHz upsamples by 8, 5, 4, 2 and DAC 44.1 kHz by 8, 8, 4, 2. These tracks are the white-box
playground of the attacks: we know where the artifacts are before looking.

`uv run python -m ai_music_detector.data.reconstruct encodec` (or dac) writes
data/interim/reconstructions/<codec>/<track_id>.wav and a tracks.csv next to them.
"""

import sys

import dac
import polars as pl
import soundfile as sf
import torch
from encodec import EncodecModel

from ai_music_detector.dsp.audio import load_audio
from ai_music_detector.paths import FMA_DIR, PROCESSED_DIR, RECONSTRUCTIONS_DIR


def load_codec(codec: str, device: str) -> tuple[torch.nn.Module, int]:
    """The pretrained model and its sample rate. Encodec runs at 6 kbit/s, DAC with all its codebooks."""
    if codec == "encodec":
        model = EncodecModel.encodec_model_24khz()
        model.set_target_bandwidth(6.0)
        return model.to(device).eval(), model.sample_rate
    if codec == "dac":
        model = dac.DAC.load(dac.utils.download(model_type="44khz"))
        return model.to(device).eval(), model.sample_rate
    raise ValueError(f"unknown codec {codec!r}, expected encodec or dac")


def reconstruct(codec: str, n_tracks: int = 300, device: str = "cuda", seed: int = 0) -> None:
    """Encode and decode `n_tracks` full-length (>= 29 s) tracks of the FMA test split, mixed to mono."""
    model, sample_rate = load_codec(codec, device)
    tracks = (
        pl.read_csv(PROCESSED_DIR / "fma_small.csv")
        .filter((pl.col("split") == "test") & (pl.col("duration") >= 29))
        .sort("track_id")
        .sample(n_tracks, seed=seed)
        .sort("track_id")
    )
    dest = RECONSTRUCTIONS_DIR / codec
    dest.mkdir(parents=True, exist_ok=True)

    for i, row in enumerate(tracks.iter_rows(named=True), 1):
        path = dest / f"{row['track_id']:06d}.wav"
        if path.exists():
            continue
        waveform = load_audio(FMA_DIR / row["path"], sample_rate).mean(dim=0)
        with torch.no_grad():
            x = waveform.view(1, 1, -1).to(device)
            # DAC wants a whole number of hops; both codecs may return a few extra samples
            y = model(model.preprocess(x, sample_rate))["audio"] if codec == "dac" else model(x)
        sf.write(path, y[0, 0, : waveform.shape[-1]].cpu().numpy(), sample_rate, subtype="PCM_16")
        if i % 50 == 0:
            print(f"{codec}: {i}/{n_tracks}")

    tracks.select(
        "track_id",
        "artist_id",
        "genre",
        path=pl.format("{}/{}.wav", pl.lit(codec), pl.col("track_id").cast(pl.String).str.zfill(6)),
    ).write_csv(dest / "tracks.csv")


if __name__ == "__main__":
    reconstruct(sys.argv[1])
