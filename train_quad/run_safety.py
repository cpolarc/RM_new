"""A benchmark directory represents a single experiment with fixed settings."""
from pathlib import Path

def fresh_evaluation(path):
    path=Path(path)
    path.mkdir(exist_ok=True,parents=True)
    if any(path.iterdir()):
        raise FileExistsError(f'evaluation directory must be empty: {path}')
