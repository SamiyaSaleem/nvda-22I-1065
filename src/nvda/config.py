from __future__ import annotations
import os
from dataclasses import dataclass
from pathlib import Path

class ConfigError(RuntimeError):
    """Raised when required configuration is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    roll_no: str
    data_mode: str
    dataset_path: Path
    market_api_url: str
    market_api_token: str
    session_id: str
    poll_seconds: float
    bars_limit: int
    evidence_path: Path
    mlflow_tracking_uri: str
    http_timeout: float
    symbol: str = "NVDA"

    @property
    def is_replay(self) -> bool:
        return self.data_mode == "replay"

    def redacted(self) -> dict:
        """Safe-to-log view: the token is never printed."""
        return {
            "roll_no": self.roll_no,
            "data_mode": self.data_mode,
            "dataset_path": str(self.dataset_path),
            "market_api_url": self.market_api_url,
            "market_api_token": "***" if self.market_api_token else "",
            "session_id": self.session_id,
            "poll_seconds": self.poll_seconds,
            "bars_limit": self.bars_limit,
            "evidence_path": str(self.evidence_path),
            "mlflow_tracking_uri": self.mlflow_tracking_uri,
        }


def _float(env: dict, name: str, default: str) -> float:
    raw = env.get(name, default) or default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from exc
    if value <= 0:
        raise ConfigError(f"{name} must be positive, got {value}")
    return value


def load_settings(env: dict | None = None) -> Settings:
    env = os.environ if env is None else env
    roll_no = (env.get("ROLL_NO") or "").strip()
    if not roll_no:
        raise ConfigError("ROLL_NO is required (string, keep leading zeros)")

    data_mode = (env.get("DATA_MODE") or "offline").strip().lower()
    if data_mode not in {"offline", "replay"}:
        raise ConfigError(f"DATA_MODE must be 'offline' or 'replay', got {data_mode!r}")

    raw_limit = env.get("BARS_LIMIT") or "750"
    try:
        bars_limit = int(raw_limit)
    except ValueError as exc:
        raise ConfigError(f"BARS_LIMIT must be an integer, got {raw_limit!r}") from exc
    if not 1 <= bars_limit <= 1500:
        raise ConfigError(f"BARS_LIMIT must be in [1, 1500], got {bars_limit}")

    url = (env.get("MARKET_API_URL") or "").strip().rstrip("/")
    token = (env.get("MARKET_API_TOKEN") or "").strip()
    session_id = (env.get("SESSION_ID") or "").strip()
    if data_mode == "replay":
        missing = [n for n, v in (("MARKET_API_URL", url), ("MARKET_API_TOKEN", token),
                                  ("SESSION_ID", session_id)) if not v]
        if missing:
            raise ConfigError(f"Replay mode requires {', '.join(missing)}; refusing to start the listener")
        if url.endswith("/v1"):
            raise ConfigError("MARKET_API_URL must be the base URL WITHOUT /v1")

    evidence = Path(env.get("EVIDENCE_PATH") or "/evidence")
    return Settings(
        roll_no=roll_no,
        data_mode=data_mode,
        dataset_path=Path(env.get("DATASET_PATH") or "/data/nvda.csv"),
        market_api_url=url,
        market_api_token=token,
        session_id=session_id,
        poll_seconds=_float(env, "POLL_SECONDS", "5"),
        bars_limit=bars_limit,
        evidence_path=evidence,
        mlflow_tracking_uri=(env.get("MLFLOW_TRACKING_URI") or f"file:{evidence / 'mlruns'}"),
        http_timeout=_float(env, "HTTP_TIMEOUT_SECONDS", "10"),
    )
