"""File-backed storage for the sign-off app.

Layout (all paths relative to the repository root):
- clinician/signoff/registry.yaml        decisions, review packets and the NMI readiness audit (edited by hand)
- outputs/signoff/packets/<id>.json      review items shown to raters (git-ignored; rebuilt by build_packets.py)
- outputs/signoff/keys/<id>.json         the judge's answers and sampling strata, never sent to the browser
- outputs/signoff/drafts.json            current draft lists read from the code and configs
- clinician/signoff/responses/           everything the clinicians enter, plus an append-only audit log

Every write is validated against the registry and the packet, written atomically, and appended to
responses/audit_log.jsonl with a UTC timestamp.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

ROOT = Path(__file__).resolve().parents[3]
RATER_RE = re.compile(r"^[A-Z]{2,4}[0-9]?$")
DECISION_CHOICES = ("approve", "approve_with_changes", "reject", "defer")
READINESS_STATUSES = ("done", "partial", "open", "blocked", "not_started")
MAX_TEXT = 20000


class SignoffError(ValueError):
    """A request the store refuses (unknown id, bad initials, invalid value)."""


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_json(path: Path, default):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, ensure_ascii=False, indent=1, sort_keys=True)
            fh.write("\n")
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


class Store:
    def __init__(self, root: Path = ROOT, registry: Optional[Path] = None, responses: Optional[Path] = None,
                 outputs: Optional[Path] = None):
        self.root = Path(root)
        self.registry_path = registry or self.root / "clinician" / "signoff" / "registry.yaml"
        self.resp = responses or self.root / "clinician" / "signoff" / "responses"
        out = outputs or self.root / "outputs" / "signoff"
        self.packet_dir, self.key_dir, self.drafts_path = out / "packets", out / "keys", out / "drafts.json"
        self._lock = threading.Lock()
        self._packets: Dict[str, Any] = {}

    # ---------------------------------------------------------------- reading
    def registry(self) -> Dict[str, Any]:
        return yaml.safe_load(self.registry_path.read_text(encoding="utf-8"))

    def drafts(self) -> Dict[str, Any]:
        return _read_json(self.drafts_path, {})

    def packet_ids(self) -> List[str]:
        return [p["id"] for p in self.registry().get("packets", []) if (self.packet_dir / f"{p['id']}.json").exists()]

    def packet(self, pid: str) -> Dict[str, Any]:
        if pid not in self.packet_ids():
            raise SignoffError(f"unknown or unbuilt packet {pid!r}")
        path = self.packet_dir / f"{pid}.json"
        mtime = path.stat().st_mtime
        cached = self._packets.get(pid)
        if not cached or cached[0] != mtime:
            cached = (mtime, json.loads(path.read_text(encoding="utf-8")))
            self._packets[pid] = cached
        return cached[1]

    def keys(self, pid: str) -> Dict[str, Any]:
        return _read_json(self.key_dir / f"{pid}.json", {"items": {}})

    def reviews(self, pid: str, rater: str) -> Dict[str, Any]:
        self._check_rater(rater)
        self.packet(pid)
        return _read_json(self.resp / "reviews" / rater / f"{pid}.json", {})

    def raters(self, pid: str) -> List[str]:
        d = self.resp / "reviews"
        if not d.exists():
            return []
        return sorted(r.name for r in d.iterdir() if RATER_RE.match(r.name) and (r / f"{pid}.json").exists())

    def decisions(self) -> Dict[str, List[Dict[str, Any]]]:
        return _read_json(self.resp / "decisions.json", {})

    def notes(self) -> Dict[str, List[Dict[str, Any]]]:
        return _read_json(self.resp / "readiness_notes.json", {})

    def progress(self) -> Dict[str, Dict[str, int]]:
        out = {}
        for pid in self.packet_ids():
            out[pid] = {r: len(_read_json(self.resp / "reviews" / r / f"{pid}.json", {})) for r in self.raters(pid)}
        return out

    # ---------------------------------------------------------------- writing
    def save_review(self, pid: str, rater: str, item_id: str, response: Dict[str, Any]) -> Dict[str, Any]:
        self._check_rater(rater)
        pk = self.packet(pid)
        if item_id not in {it["id"] for it in pk["items"]}:
            raise SignoffError(f"unknown item {item_id!r} in {pid}")
        clean = self._validate_response(pk, response)
        entry = dict(clean, saved_at=_now())
        with self._lock:
            path = self.resp / "reviews" / rater / f"{pid}.json"
            data = _read_json(path, {})
            data[item_id] = entry
            _write_json(path, data)
            self._log("review", {"packet": pid, "rater": rater, "item": item_id, "response": entry})
        return entry

    def save_decision(self, did: str, rater: str, choice: str, value: str = "", rationale: str = "") -> Dict[str, Any]:
        self._check_rater(rater)
        if did not in {d["id"] for d in self.registry().get("decisions", [])}:
            raise SignoffError(f"unknown decision {did!r}")
        if choice not in DECISION_CHOICES:
            raise SignoffError(f"choice must be one of {DECISION_CHOICES}")
        value, rationale = self._text(value), self._text(rationale)
        if choice in ("approve_with_changes", "reject") and not rationale.strip():
            raise SignoffError("give a reason when approving with changes or rejecting")
        entry = {"rater": rater, "choice": choice, "value": value, "rationale": rationale, "saved_at": _now()}
        with self._lock:
            data = self.decisions()
            data.setdefault(did, []).append(entry)
            _write_json(self.resp / "decisions.json", data)
            self._log("decision", {"decision": did, **entry})
        return entry

    def save_note(self, rid: str, rater: str, text: str, status: str = "") -> Dict[str, Any]:
        self._check_rater(rater)
        if rid not in {r["id"] for r in self.registry().get("readiness", [])}:
            raise SignoffError(f"unknown readiness item {rid!r}")
        if status and status not in READINESS_STATUSES:
            raise SignoffError(f"status must be one of {READINESS_STATUSES}")
        entry = {"rater": rater, "text": self._text(text), "status": status, "saved_at": _now()}
        with self._lock:
            data = self.notes()
            data.setdefault(rid, []).append(entry)
            _write_json(self.resp / "readiness_notes.json", data)
            self._log("note", {"readiness": rid, **entry})
        return entry

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _check_rater(rater: str) -> None:
        if not isinstance(rater, str) or not RATER_RE.match(rater):
            raise SignoffError("initials must be 2-4 capital letters, optionally followed by one digit")

    @staticmethod
    def _text(v: Any) -> str:
        if v is None:
            return ""
        if not isinstance(v, str):
            raise SignoffError("text fields must be strings")
        if len(v) > MAX_TEXT:
            raise SignoffError(f"text longer than {MAX_TEXT} characters")
        return v

    def _validate_response(self, pk: Dict[str, Any], response: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(response, dict):
            raise SignoffError("response must be an object")
        fields = {f["name"]: f for f in pk["fields"]}
        unknown = set(response) - set(fields)
        if unknown:
            raise SignoffError(f"unknown fields {sorted(unknown)}")
        out = {}
        for name, f in fields.items():
            v = response.get(name, "")
            if f["type"] == "choice":
                allowed = [o["value"] for o in f["options"]]
                if v in ("", None):
                    if f.get("required"):
                        raise SignoffError(f"'{f['label']}' is required")
                    v = ""
                elif v not in allowed:
                    raise SignoffError(f"'{f['label']}' must be one of {allowed}")
            else:
                v = self._text(v)
            out[name] = v
        return out

    def _log(self, kind: str, payload: Dict[str, Any]) -> None:
        self.resp.mkdir(parents=True, exist_ok=True)
        with (self.resp / "audit_log.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"at": _now(), "kind": kind, **payload}, ensure_ascii=False) + "\n")
