from __future__ import annotations
import datetime as dt
import json
import logging
import os
import shutil
import threading
from pathlib import Path
from .model import load_artifact, sha256_file

log = logging.getLogger(__name__)


def utcnow() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class Registry:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "candidates").mkdir(exist_ok=True)
        self.path = self.root / "registry.json"
        self._lock = threading.RLock()

    def load(self) -> dict:
        with self._lock:
            if not self.path.exists():
                return {"serving": None, "models": {}, "history": []}
            return json.loads(self.path.read_text())

    def _save(self, data: dict) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True))
        os.replace(tmp, self.path)

    def record(self, action: str, info: dict) -> None:
        with self._lock:
            data = self.load()
            data["history"].append({"ts": utcnow(), "action": action, **info})
            self._save(data)

    def serving_version(self) -> str | None:
        return self.load().get("serving")

    def next_version(self) -> str:
        data = self.load()
        return f"nvda-v{len(data['models']) + 1}"

    def serving_meta(self) -> dict | None:
        data = self.load()
        version = data.get("serving")
        return data["models"].get(version) if version else None


    def promote(self, candidate_path: str | Path, meta: dict, version: str | None = None) -> str:
        with self._lock:
            data = self.load()
            version = version or f"nvda-v{len(data['models']) + 1}"
            target = self.root / f"{version}.joblib"
            shutil.copy2(candidate_path, target)
            sha = sha256_file(target)
            if meta.get("model_sha256") and meta["model_sha256"] != sha:
                raise RuntimeError("copied artifact hash differs from candidate hash")
            previous = data.get("serving")
            data["models"][version] = {**meta, "version": version, "path": target.name,
                                       "model_sha256": sha, "promoted_at": utcnow(),
                                       "previous_version": previous}
            data["serving"] = version
            data["history"].append({"ts": utcnow(), "action": "PROMOTE", "version": version,
                                    "previous_version": previous, "model_sha256": sha,
                                    "candidate_id": meta.get("candidate_id"),
                                    "mlflow_run_id": meta.get("mlflow_run_id")})
            self._save(data)
            return version

    def rollback(self, to_version: str | None = None, reason: str = "manual") -> str:
        with self._lock:
            data = self.load()
            current = data.get("serving")
            if to_version is None:
                to_version = (data["models"].get(current) or {}).get("previous_version")
            if not to_version or to_version not in data["models"]:
                raise RuntimeError(f"no valid rollback target (current={current})")
            data["serving"] = to_version
            data["history"].append({"ts": utcnow(), "action": "ROLLBACK", "from": current,
                                    "to": to_version, "reason": reason})
            self._save(data)
            return to_version

    def load_serving(self) -> tuple[dict | None, dict | None]:
        """Load the serving artifact, verifying its hash. On failure fall back to the
        most recent older promoted version that verifies, and record the rollback."""
        with self._lock:
            data = self.load()
            version = data.get("serving")
            if not version:
                return None, None
            ordered = sorted(data["models"], key=lambda v: int(v.rsplit("v", 1)[-1]), reverse=True)
            tried = [version] + [v for v in ordered if v != version and
                                 int(v.rsplit("v", 1)[-1]) < int(version.rsplit("v", 1)[-1])]
            for candidate in tried:
                meta = data["models"][candidate]
                path = self.root / meta["path"]
                try:
                    if sha256_file(path) != meta["model_sha256"]:
                        raise ValueError("sha256 mismatch")
                    artifact = load_artifact(path)
                except Exception as exc:  
                    log.error("Model %s failed verification/load: %s", candidate, exc)
                    continue
                if candidate != version:
                    self.rollback(candidate, reason=f"serving {version} failed verification")
                return artifact, data["models"][candidate]
            return None, None
