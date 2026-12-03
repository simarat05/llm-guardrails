import hashlib
import json
import logging
import os
import sqlite3
from contextlib import closing
from pathlib import Path

log = logging.getLogger(__name__)

DEFAULT_DB = Path(__file__).resolve().parent.parent / "data" / "decisions.db"
PREVIEW_CHARS = 200

SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    endpoint TEXT NOT NULL,
    allowed INTEGER NOT NULL,
    stage TEXT,
    blocked_by TEXT,
    text_sha256 TEXT NOT NULL,
    text_preview TEXT,
    verdicts TEXT NOT NULL,
    total_ms REAL NOT NULL
)
"""


def _verdicts_json(*stage_results):
    rows = []
    for stage, res in stage_results:
        if res is None:
            continue
        for v in res.verdicts:
            d = v.model_dump(mode="json", exclude={"modified_text"})
            d["stage"] = stage
            rows.append(d)
    return json.dumps(rows)


class DecisionLog:
    def __init__(self, path=None):
        self.path = Path(path or os.getenv("GUARDRAILS_DB") or DEFAULT_DB)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as conn:
            conn.execute(SCHEMA)
            conn.commit()

    def _insert(self, endpoint, original, allowed, stage, blocked_by,
                preview, verdicts, total_ms):
        digest = hashlib.sha256(original.encode("utf-8")).hexdigest()
        try:
            # One short-lived connection per write: safe with FastAPI's worker threads
            with closing(sqlite3.connect(self.path)) as conn:
                conn.execute(
                    "INSERT INTO decisions (endpoint, allowed, stage, blocked_by, "
                    "text_sha256, text_preview, verdicts, total_ms) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (endpoint, int(allowed), stage, blocked_by, digest,
                     (preview or "")[:PREVIEW_CHARS], verdicts, total_ms),
                )
                conn.commit()
        except Exception:
            log.exception("could not write the decision log")  # never break the request

    def record_check(self, original, res):
        self._insert(
            "check", original, res.allowed,
            None if res.allowed else "input", res.blocked_by,
            res.final_text, _verdicts_json(("input", res)), res.total_ms,
        )

    def record_chat(self, original, res, endpoint="chat"):
        out = res.output_check
        total = res.input_check.total_ms + (out.total_ms if out else 0.0)
        self._insert(
            endpoint, original, res.allowed, res.blocked_stage, res.blocked_by,
            res.input_check.final_text,  # the masked input, never the model's answer
            _verdicts_json(("input", res.input_check), ("output", out)), total,
        )

    def summary(self):
        with closing(sqlite3.connect(self.path)) as conn:
            total, allowed, avg_ms = conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(allowed), 0), COALESCE(AVG(total_ms), 0) "
                "FROM decisions"
            ).fetchone()
            blocks = conn.execute(
                "SELECT stage, blocked_by, COUNT(*) FROM decisions "
                "WHERE allowed = 0 GROUP BY stage, blocked_by ORDER BY 3 DESC"
            ).fetchall()
        return {"total": total, "allowed": allowed, "blocked": total - allowed,
                "avg_ms": round(avg_ms, 1), "blocks": blocks}