#!/usr/bin/env python3
"""Backward-compatible entry point for the QuantFactorLab research pipeline.

The implementation lives in ``src/quantfactorlab``. Keeping this small entry
point preserves the original coursework command::

    python code.py --data-dir PATH --strict-data-range
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Re-export the historical public API so existing notebooks keep working.
from quantfactorlab.api import *  # noqa: F401,F403,E402
from quantfactorlab.cli import main  # noqa: E402


if __name__ == "__main__":
    warnings.warn(
        "code.py is a backward-compatible entry point; prefer `python -m quantfactorlab` after installation.",
        FutureWarning,
        stacklevel=1,
    )
    main()
