import numpy as np
import pytest
import torch

from ai_music_detector.data.authors import AUTHORS_DATA, load_ai_vs_human, load_authors_fakeprints


def write_npz(path, fakeprints, sample_rate=16_000, attack_factors=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if attack_factors is None:
        attack_factors = np.ones(len(fakeprints))
    np.savez(path, stft=fakeprints, attack_factors=attack_factors, sampling_rate=sample_rate)


def test_concatenates_files_and_drops_non_finite_rows(tmp_path):
    first = np.zeros((3, 5), dtype=np.float32)
    first[1, 2] = np.nan
    write_npz(tmp_path / "suno_v3_5/train/noattack/fakeprints_01.npz", first)
    write_npz(tmp_path / "suno_v3_5/train/noattack/fakeprints_02.npz", np.ones((2, 5), dtype=np.float32))
    fakeprints, factors, sample_rate = load_authors_fakeprints("suno_v3_5", "train", "noattack", root=tmp_path)
    assert fakeprints.shape == (4, 5)
    assert factors.shape == (4,)
    assert sample_rate == 16_000
    assert torch.isfinite(fakeprints).all()


def test_missing_folder_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_authors_fakeprints("suno_v3_5", "train", "noattack", root=tmp_path)


@pytest.mark.skipif(not AUTHORS_DATA.exists(), reason="authors' data not downloaded")
def test_real_files():
    fakeprints, _, sample_rate = load_authors_fakeprints("suno_v5", "test", "noattack")
    assert fakeprints.shape == (1000, 8193)
    assert sample_rate == 44_100


def test_ai_vs_human_puts_ai_first_with_label_one(tmp_path):
    write_npz(
        tmp_path / "udio_v120/test/resample/f.npz", np.full((2, 5), 7.0, dtype=np.float32), attack_factors=[0.9, 1.1]
    )
    write_npz(
        tmp_path / "human_16000/test/resample/f.npz", np.zeros((3, 5), dtype=np.float32), attack_factors=[1.2] * 3
    )
    fakeprints, labels, factors, sample_rate = load_ai_vs_human("udio_v120", "test", "resample", root=tmp_path)
    assert fakeprints.shape == (5, 5)
    assert labels.tolist() == [1.0, 1.0, 0.0, 0.0, 0.0]
    assert (fakeprints[labels == 1] == 7.0).all()
    assert factors.tolist() == pytest.approx([0.9, 1.1, 1.2, 1.2, 1.2])
    assert sample_rate == 16_000


def test_ai_vs_human_refuses_mixed_sample_rates(tmp_path):
    write_npz(tmp_path / "suno_v5/train/noattack/f.npz", np.zeros((2, 5), dtype=np.float32), sample_rate=44_100)
    write_npz(tmp_path / "human_44100/train/noattack/f.npz", np.zeros((2, 5), dtype=np.float32), sample_rate=16_000)
    with pytest.raises(ValueError, match="44100"):
        load_ai_vs_human("suno_v5", "train", root=tmp_path)
