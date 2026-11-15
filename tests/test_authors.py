import numpy as np
import pytest
import torch

from ai_music_detector.data.authors import AUTHORS_DATA, load_authors_fakeprints


def write_npz(path, fakeprints, sample_rate=16_000):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, stft=fakeprints, attack_factors=np.ones(len(fakeprints)), sampling_rate=sample_rate)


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
