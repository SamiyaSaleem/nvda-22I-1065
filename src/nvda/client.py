from __future__ import annotations
from dataclasses import dataclass
import requests


class TransportError(RuntimeError):
    """Network-level failure (no HTTP status)."""


@dataclass
class Response:
    status: int
    body: dict | None
    retry_after: float | None = None


class MarketClient:
    def __init__(self, base_url: str, token: str, timeout: float = 10.0):
        if not base_url or not token:
            raise ValueError("MarketClient requires base URL and token")
        self.base = base_url.rstrip("/")
        self.timeout = timeout
        self._session = requests.Session()
        self._session.headers.update({"Authorization": f"Bearer {token}", "Accept": "application/json"})

    def _call(self, method: str, path: str, **kwargs) -> Response:
        try:
            resp = self._session.request(method, f"{self.base}{path}", timeout=self.timeout, **kwargs)
        except requests.RequestException as exc:
            raise TransportError(f"{type(exc).__name__}: {exc}") from None  
        try:
            body = resp.json()
        except ValueError:
            body = None
        retry_after = None
        if resp.headers.get("Retry-After"):
            try:
                retry_after = float(resp.headers["Retry-After"])
            except ValueError:
                retry_after = None
        return Response(resp.status_code, body, retry_after)

    def session(self) -> Response:
        return self._call("GET", "/v1/session")

    def bars(self, limit: int) -> Response:
        return self._call("GET", "/v1/bars", params={"limit": limit})

    def submit_prediction(self, payload: dict) -> Response:
        return self._call("POST", "/v1/predictions", json=payload)

    def submit_agent_event(self, payload: dict) -> Response:
        return self._call("POST", "/v1/agent-events", json=payload)
