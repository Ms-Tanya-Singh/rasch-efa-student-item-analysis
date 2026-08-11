from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "synthetic"
OUTPUTS = ROOT / "outputs" / "synthetic"
FIGURES = ROOT / "figures" / "synthetic"
SEED = 20250811
N_STUDENTS = 500
N_ITEMS = 24
LABEL = "DEMONSTRATION / SYNTHETIC ONLY"

def ensure_directories() -> None:
    for directory in (DATA, OUTPUTS, FIGURES):
        directory.mkdir(parents=True, exist_ok=True)

