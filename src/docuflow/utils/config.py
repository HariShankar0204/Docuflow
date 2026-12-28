"""Config loading, hashing, and git metadata helpers."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file and return a top-level dictionary."""
    yaml_path = Path(path)
    with yaml_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping at root of {yaml_path}, got {type(data).__name__}")
    return data


def load_env_file(env_path: str | Path = ".env") -> None:
    """Load environment variables from a local .env file without overriding existing env."""
    path = Path(env_path)
    if path.exists():
        load_dotenv(dotenv_path=path, override=False)


def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the lowercase SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def get_git_commit() -> str:
    """Return current HEAD commit hash, or 'unknown' if git is unavailable."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"
