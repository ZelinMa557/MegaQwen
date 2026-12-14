import sys
from pathlib import Path

# mlx-vlm is vendored into .deps for local development; a normal install puts it
# on sys.path already.
_DEPS = Path(__file__).resolve().parents[1] / ".deps"
if _DEPS.is_dir() and str(_DEPS) not in sys.path:
    sys.path.insert(0, str(_DEPS))
