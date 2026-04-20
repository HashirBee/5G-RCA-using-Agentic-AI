from __future__ import annotations

import os
from pathlib import Path

_LOADED_ENV_FILES: set[Path] = set()


def load_project_env(project_root: Path) -> None:
    """Load key/value pairs from `<project_root>/.env` into `os.environ`.

    Existing environment variables take precedence over values in `.env`.
    """

    env_path = Path(project_root).resolve() / ".env"
    if env_path in _LOADED_ENV_FILES or not env_path.exists() or not env_path.is_file():
        return

    for raw_line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue

        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]

        os.environ.setdefault(key, value)

    _LOADED_ENV_FILES.add(env_path)
