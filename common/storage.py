"""Save and load Q-tables without silently replacing earlier ones."""
from pathlib import Path
import pickle

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
RESULTS = ROOT / "results"


def check_writable(path, overwrite):
    if Path(path).exists() and not overwrite:
        raise SystemExit(f"{path} already exists. Pass --overwrite to replace it, "
                         "or --output to save somewhere else.")


def save_q(q, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(q, f)


def load_q(path, shape):
    """Load a Q-table. Only open pickles you trust: unpickling can run code."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"No Q-table at {path}. Train one first, or pass --model.")
    with open(path, "rb") as f:
        q = pickle.load(f)
    if q.shape != tuple(shape):
        raise SystemExit(f"{path} has shape {q.shape}, but this agent expects {tuple(shape)}.")
    return q
