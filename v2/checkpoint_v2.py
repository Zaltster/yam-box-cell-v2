"""Shared atomic writes and DEV scoring for V2 PPO."""
import contextlib
import os
from pathlib import Path
import tempfile


@contextlib.contextmanager
def atomic_file(path):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix="."+path.name, delete=False) as f:
        tmp = Path(f.name)
        try:
            yield f
            f.flush()
            os.fsync(f.fileno())
            f.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def score(examine, unpack):
    for metrics in (examine, unpack):
        rate = float(metrics["pass_rate"])
        if metrics["n"] <= 0 or not 0 <= rate <= 1:
            raise ValueError("Invalid or empty DEV evaluation")
    return 0.8 * examine["pass_rate"] + 0.2 * unpack["pass_rate"]
