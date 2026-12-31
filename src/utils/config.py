"""Configuration loading, environment expansion and path resolution."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


class ConfigError(RuntimeError):
    """Raised when a configuration file is missing or invalid."""


def load_dotenv(path: Path | str | None = None) -> None:
    """Load KEY=VALUE pairs from a .env file without overriding existing env vars."""
    env_path = Path(path) if path else PROJECT_ROOT / ".env"
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):
        def replace(match: re.Match[str]) -> str:
            name, default = match.group(1), match.group(2)
            env_value = os.environ.get(name)
            if env_value is not None:
                return env_value
            return default if default is not None else match.group(0)

        return _ENV_PATTERN.sub(replace, value)
    if isinstance(value, list):
        return [_expand_env(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand_env(item) for key, item in value.items()}
    return value


def config_dir() -> Path:
    return PROJECT_ROOT / "configs"


def load_yaml(path: Path | str) -> dict[str, Any]:
    file_path = Path(path)
    if not file_path.is_file():
        raise ConfigError(f"Configuration file not found: {file_path}")
    try:
        data = yaml.safe_load(file_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {file_path}: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"Expected a mapping at top level of {file_path}")
    return data


def load_config(name: str, base_dir: Path | str | None = None) -> dict[str, Any]:
    """Load a named YAML config, expanding ${ENV:-default} placeholders."""
    load_dotenv()
    directory = Path(base_dir) if base_dir else config_dir()
    filename = name if str(name).endswith((".yaml", ".yml")) else f"{name}.yaml"
    return _expand_env(load_yaml(directory / filename))


def load_dataset_config(base_dir: Path | str | None = None) -> dict[str, Any]:
    return load_config("dataset", base_dir=base_dir)


def resolve_path(value: str | Path, base: Path | str | None = None) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (Path(base) if base else PROJECT_ROOT) / path
