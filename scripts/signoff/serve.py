"""Local web app for clinician sign-off, blinded item review and the NMI readiness audit.

    python scripts/signoff/build_packets.py      # once, or after the evaluations change
    python scripts/signoff/serve.py              # then open http://127.0.0.1:8765

Binds to 127.0.0.1 only. Answers are written to clinician/signoff/responses/ (see clinician/signoff/README.md).
Standard library only; no data leaves the machine.
"""
from __future__ import annotations

import argparse
import json
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from clinblueprint.signoff.results import decision_state, packet_results  # noqa: E402
from clinblueprint.signoff.store import SignoffError, Store  # noqa: E402

APP = ROOT / "clinician" / "signoff" / "app"
STATIC = {"/": ("index.html", "text/html; charset=utf-8"), "/index.html": ("index.html", "text/html; charset=utf-8"),
          "/app.js": ("app.js", "text/javascript; charset=utf-8"), "/app.css": ("app.css", "text/css; charset=utf-8")}
MAX_BODY = 1_000_000
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; "
       "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


def bootstrap(store: Store) -> dict:
    reg = store.registry()
    drafts = store.drafts()
    decisions = []
    for d in reg.get("decisions", []):
        d = dict(d)
        if d.get("draft_from"):
            d["draft"] = drafts.get(d["draft_from"], "(draft not built: run scripts/signoff/build_packets.py)")
        decisions.append(d)
    packets = []
    built = set(store.packet_ids())
    for p in reg.get("packets", []):
        meta = dict(p, built=p["id"] in built)
        if meta["built"]:
            pk = store.packet(p["id"])
            meta.update(title=pk["title"], n=len(pk["items"]), instructions=pk["instructions"], fields=pk["fields"],
                        blinded=bool(pk.get("compare")))
        packets.append(meta)
    return {"updated": str(reg.get("updated", "")), "decisions": decisions, "packets": packets,
            "unavailable": reg.get("unavailable", []), "readiness": reg.get("readiness", []),
            "decision_log": store.decisions(), "notes": store.notes(), "progress": store.progress(),
            "decision_state": decision_state(store), "drafts_meta": {k: v for k, v in drafts.items()
                                                                     if k.endswith("_meta")}}


class Handler(BaseHTTPRequestHandler):
    store: Store
    port: int
    server_version = "ClinBlueprintSignoff/1"

    def log_message(self, fmt, *args):  # quieter console: method and path only
        sys.stderr.write(f"{self.command} {urlparse(self.path).path} -> {args[1] if len(args) > 1 else ''}\n")

    # ------------------------------------------------------------------ plumbing
    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").lower()
        return host in {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}

    def _send(self, status: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, status: int = 200) -> None:
        self._send(status, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _error(self, status: int, msg: str) -> None:
        self._json({"error": msg}, status)

    # ------------------------------------------------------------------ GET
    def do_GET(self):  # noqa: N802
        if not self._host_ok():
            return self._error(HTTPStatus.FORBIDDEN, "bad host")
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/favicon.ico":
                return self._send(204, b"", "image/x-icon")
            if u.path in STATIC:
                name, ctype = STATIC[u.path]
                return self._send(200, (APP / name).read_bytes(), ctype)
            if u.path == "/api/bootstrap":
                return self._json(bootstrap(self.store))
            if u.path == "/api/packet":
                return self._json(self.store.packet(q.get("id", "")))
            if u.path == "/api/reviews":
                return self._json(self.store.reviews(q.get("packet", ""), q.get("rater", "")))
            if u.path == "/api/results":
                rater = q.get("rater", "")
                return self._json({pid: packet_results(self.store, pid, rater) for pid in self.store.packet_ids()})
        except SignoffError as e:
            return self._error(HTTPStatus.BAD_REQUEST, str(e))
        return self._error(HTTPStatus.NOT_FOUND, "not found")

    # ------------------------------------------------------------------ POST
    def do_POST(self):  # noqa: N802
        if not self._host_ok():
            return self._error(HTTPStatus.FORBIDDEN, "bad host")
        # A custom header forces a CORS preflight, which this server never grants, so other sites cannot post here.
        if self.headers.get("X-Signoff") != "1" or "application/json" not in (self.headers.get("Content-Type") or ""):
            return self._error(HTTPStatus.FORBIDDEN, "missing app header")
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > MAX_BODY:
            return self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "body size")
        try:
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            if not isinstance(body, dict):
                raise SignoffError("body must be an object")
            path = urlparse(self.path).path
            if path == "/api/review":
                return self._json(self.store.save_review(body.get("packet", ""), body.get("rater", ""),
                                                         body.get("item_id", ""), body.get("response") or {}))
            if path == "/api/decision":
                return self._json(self.store.save_decision(body.get("id", ""), body.get("rater", ""),
                                                           body.get("choice", ""), body.get("value", ""),
                                                           body.get("rationale", "")))
            if path == "/api/note":
                return self._json(self.store.save_note(body.get("id", ""), body.get("rater", ""),
                                                       body.get("text", ""), body.get("status", "")))
        except (SignoffError, json.JSONDecodeError, UnicodeDecodeError) as e:
            return self._error(HTTPStatus.BAD_REQUEST, str(e))
        return self._error(HTTPStatus.NOT_FOUND, "not found")

    def do_OPTIONS(self):  # noqa: N802 - never grant cross-origin access
        self._error(HTTPStatus.FORBIDDEN, "cross-origin requests are not allowed")


def make_server(store: Store, port: int) -> ThreadingHTTPServer:
    handler = type("BoundHandler", (Handler,), {"store": store, "port": port})
    return ThreadingHTTPServer(("127.0.0.1", port), handler)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    store = Store()
    if not store.packet_ids():
        print("No review packets yet: run  python scripts/signoff/build_packets.py", file=sys.stderr)
    srv = make_server(store, args.port)
    print(f"Clinician sign-off app: http://127.0.0.1:{args.port}  (local only; Ctrl-C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
