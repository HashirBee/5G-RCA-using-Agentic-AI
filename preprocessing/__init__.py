"""Compatibility package for direct `python -m preprocessing...` execution.

This project keeps source code under `src/preprocessing` to follow modern
packaging practices. Extending `__path__` here allows local repo execution
without requiring an editable install first.
"""

from pathlib import Path
from pkgutil import extend_path

__path__ = extend_path(__path__, __name__)

src_package_dir = Path(__file__).resolve().parent.parent / "src" / "preprocessing"
if src_package_dir.exists():
    __path__.append(str(src_package_dir))
