"""Where the project keeps its files on disk. Nothing under data/ or checkpoints/ is versioned."""

from pathlib import Path

ROOT = Path(__file__).parents[2]
CHECKPOINTS_DIR = ROOT / "checkpoints"

RAW_DIR = ROOT / "data" / "raw"
AUTHORS_REPO = RAW_DIR / "authors_repo"
FMA_DIR = RAW_DIR / "fma"
SONICS_DIR = RAW_DIR / "sonics"
SUNO_DIR = RAW_DIR / "suno_hf"

RECONSTRUCTIONS_DIR = ROOT / "data" / "interim" / "reconstructions"
CLIPS_DIR = ROOT / "data" / "interim" / "clips"
FAKEPRINTS_DIR = ROOT / "data" / "interim" / "fakeprints"
PROCESSED_DIR = ROOT / "data" / "processed"

FIGURES_DIR = ROOT / "figures"
