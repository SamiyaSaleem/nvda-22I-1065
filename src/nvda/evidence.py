from __future__ import annotations
import json
import os
import threading
from pathlib import Path
from .registry import utcnow

_LOCK = threading.Lock()


class EvidenceLog:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "snapshots").mkdir(exist_ok=True)

    def append(self, name: str, record: dict) -> None:
        line = json.dumps(record, ensure_ascii=False, default=str, allow_nan=False)
        if "Bearer " in line:
            raise ValueError("refusing to log a bearer token")
        with _LOCK, open(self.root / name, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def read(self, name: str) -> list[dict]:
        path = self.root / name
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def archive_snapshot(self, session_id: str, event_id: str | None, response: dict) -> str:
        """Store the ORIGINAL received snapshot; never overwritten (a later repaired
        snapshot for the same event gets a new numbered file)."""
        base = f"{session_id}__{event_id or 'warmup'}"
        n = 0
        while True:
            path = self.root / "snapshots" / f"{base}__{n}.json"
            if not path.exists():
                break
            n += 1
        path.write_text(json.dumps({"received_at": utcnow(), "response": response}, ensure_ascii=False))
        return str(path.relative_to(self.root))
