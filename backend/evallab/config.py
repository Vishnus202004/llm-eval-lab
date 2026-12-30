"""Paths and typed access to the YAML config."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "data" / "evallab.db"


class ConfigError(Exception):
    """The user asked for something the config does not have."""


@dataclass(frozen=True)
class ModelConfig:
    name: str
    provider: str
    model_id: str
    rpm: float
    input_price: float
    output_price: float
    key_name: str | None = None
    max_output_tokens: int = 2048
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def is_mock(self) -> bool:
        return self.provider == "mock"

    @property
    def full_id(self) -> str:
        return f"{self.provider}:{self.model_id}"

    @property
    def has_key(self) -> bool:
        return self.key_name is None or bool(os.getenv(self.key_name))

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        """List-price cost in USD, even when the call was on a free tier."""
        return (input_tokens * self.input_price + output_tokens * self.output_price) / 1e6


@dataclass(frozen=True)
class Config:
    models: dict[str, ModelConfig]
    default_models: list[str]
    default_judge: str

    def model(self, name: str) -> ModelConfig:
        if name not in self.models:
            raise ConfigError(f"Unknown model '{name}'. Known: {', '.join(self.models)}")
        return self.models[name]


def load_env() -> None:
    """Read .env. Called by the CLI and the API, never on import or in tests."""
    load_dotenv(ROOT / ".env")


def load_config(path: Path = ROOT / "config" / "models.yaml") -> Config:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    defaults = raw["defaults"]
    models = {
        name: ModelConfig(name=name, max_output_tokens=defaults["max_output_tokens"], **values)
        for name, values in raw["models"].items()
    }
    return Config(models, defaults["models"], defaults["judge"])


def load_thresholds(path: Path = ROOT / "config" / "thresholds.yaml") -> dict[str, dict[str, Any]]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))
