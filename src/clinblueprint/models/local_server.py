"""Client for a LOCAL OpenAI-compatible inference server (vLLM / SGLang), with concurrency.

Batch jobs (silver graphs, case extraction, judging) send many independent chat
requests; a local continuous-batching server is ~50x faster than sequential
``model.generate``. The constructor calls ``compliance.guard.assert_local`` with
the data's provenance, so credentialed text can never be sent to a non-local
endpoint through this client.

Start a server, e.g.::

    vllm serve Qwen/Qwen3.8-27B-FP8 --served-model-name teacher --host 127.0.0.1 --port 8011
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from clinblueprint.compliance.guard import assert_local


@dataclass
class ServerConfig:
    endpoint: str = "http://127.0.0.1:8011/v1"
    model: str = "teacher"
    temperature: float = 0.2
    retry_temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    presence_penalty: float = 0.0
    max_tokens: int = 4096
    enable_thinking: bool = False
    concurrency: int = 64
    timeout: int = 600
    retries: int = 12           # ~5 min of back-off: rides through a server restart
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "ServerConfig":
        d = dict(d or {})
        known = {k: d.pop(k) for k in list(d) if k in cls.__dataclass_fields__}
        cfg = cls(**known)
        cfg.extra.update(d)
        return cfg


class LocalChatClient:
    def __init__(self, cfg: ServerConfig, provenance: str):
        assert_local("vllm_local", cfg.endpoint, provenance)
        self.cfg = cfg
        self._local = threading.local()

    def _session(self):
        s = getattr(self._local, "session", None)
        if s is None:
            import requests

            s = requests.Session()
            self._local.session = s
        return s

    def _healthy(self) -> bool:
        base = self.cfg.endpoint.rstrip("/")
        base = base[: -len("/v1")] if base.endswith("/v1") else base
        try:
            return self._session().get(f"{base}/health", timeout=5).status_code == 200
        except Exception:  # noqa: BLE001
            return False

    def chat(self, messages: Sequence[Dict[str, str]], *, temperature: Optional[float] = None,
             json_schema: Optional[dict] = None, max_tokens: Optional[int] = None,
             seed: Optional[int] = None, model: Optional[str] = None,
             choice: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        c = self.cfg
        body: Dict[str, Any] = {
            "model": model or c.model, "messages": list(messages),
            "temperature": c.temperature if temperature is None else temperature,
            "top_p": c.top_p, "top_k": c.top_k, "presence_penalty": c.presence_penalty,
            "max_tokens": max_tokens or c.max_tokens,
            "chat_template_kwargs": {"enable_thinking": c.enable_thinking},
            **c.extra,
        }
        if seed is not None:
            body["seed"] = seed
        if json_schema is not None:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "output", "schema": json_schema}}
        elif choice is not None:  # the reply is exactly one of these strings (vLLM structured outputs)
            body["structured_outputs"] = {"choice": list(choice)}
        last: Optional[Exception] = None
        for t in range(self.cfg.retries):
            if not self._healthy():
                # a restarting server can accept a TCP connection before it serves requests; such a
                # request is silently dropped and the thread would wait the full read timeout
                last = RuntimeError("server not healthy")
                time.sleep(min(30.0, 2.0 * 2 ** t))
                continue
            try:
                r = self._session().post(f"{c.endpoint.rstrip('/')}/chat/completions", json=body, timeout=c.timeout)
                if r.status_code == 200:
                    js = r.json()
                    ch = js["choices"][0]
                    msg = ch.get("message") or {}
                    return {"text": msg.get("content") or "",
                            "reasoning": msg.get("reasoning_content") or msg.get("reasoning"),
                            "finish_reason": ch.get("finish_reason"), "usage": js.get("usage") or {}}
                if r.status_code == 400:  # e.g. prompt longer than the context window: do not retry
                    return {"text": "", "error": f"HTTP 400: {r.text[:300]}", "finish_reason": "error", "usage": {}}
                last = RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
            except Exception as e:  # noqa: BLE001 - connection-level
                last = e
            time.sleep(min(30.0, 2.0 * 2 ** t))
        return {"text": "", "error": str(last), "finish_reason": "error", "usage": {}}

    def map(self, fn: Callable[[Any], Any], items: Iterable[Any], *, progress_every: int = 200,
            label: str = "batch") -> List[Tuple[Any, Any]]:
        """Run ``fn(item)`` concurrently (``fn`` usually calls :meth:`chat`); returns (item, result) pairs."""
        items = list(items)
        out: List[Tuple[Any, Any]] = []
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=self.cfg.concurrency) as ex:
            futs = {ex.submit(fn, it): it for it in items}
            for i, f in enumerate(as_completed(futs), 1):
                out.append((futs[f], f.result()))
                if progress_every and i % progress_every == 0:
                    rate = i / max(1e-6, time.time() - t0)
                    print(f"[{label}] {i}/{len(items)} ({rate:.2f}/s, eta {(len(items) - i) / max(rate, 1e-6) / 60:.0f} min)",
                          flush=True)
        return out
