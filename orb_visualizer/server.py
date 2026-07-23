"""Stdlib-only SSE server that drives orb.html.

Single producer (the demo), many consumers (any open browser tabs).
Each connected client gets its own queue; the latest state snapshot
is replayed on connect so late joiners aren't stranded on a blank orb.
"""
from __future__ import annotations

import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

_HERE = Path(__file__).parent
_HTML_PATH = _HERE / "orb.html"

# Replayable snapshot of the most recent display/state. `blip` is
# transient and intentionally NOT snapshotted.
_snapshot: dict = {
    "state": "waiting",
    "primary": "",
    "subtext": "",
    "secondary": "waiting",
    "icon": "",
}
_snapshot_lock = threading.Lock()

# Connected SSE clients. Each is an mpsc-style queue carrying dicts
# of the form `{"event": str, "data": dict}` — None means shutdown.
_clients: list[queue.Queue] = []
_clients_lock = threading.Lock()

_server: Optional[ThreadingHTTPServer] = None
_server_thread: Optional[threading.Thread] = None
_server_port: Optional[int] = None

# Per-source throttle for `audio_level` emissions. The browser smooths
# missing samples with a fast lerp so 30 Hz is plenty fluid.
_LEVEL_HZ = 35
_LEVEL_MIN_INTERVAL = 1.0 / _LEVEL_HZ
_level_last_emit: dict[str, float] = {}
_level_lock = threading.Lock()


# ── HTTP handler ─────────────────────────────────────────────────────


class _Handler(BaseHTTPRequestHandler):
    # quiet — the demo prints its own logs
    def log_message(self, *_a, **_k) -> None:  # noqa: D401
        return

    def do_GET(self) -> None:  # noqa: N802
        if self.path in ("/", "/orb.html", "/index.html"):
            self._serve_html()
        elif self.path == "/events":
            self._serve_events()
        elif self.path == "/healthz":
            self._send_text(200, "ok")
        else:
            self._send_text(404, "not found")

    # ── routes ──────────────────────────────────────────────────

    def _serve_html(self) -> None:
        try:
            body = _HTML_PATH.read_bytes()
        except OSError as exc:
            self._send_text(500, f"orb.html missing: {exc}")
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _serve_events(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        q: queue.Queue = queue.Queue()
        with _clients_lock:
            _clients.append(q)

        try:
            # Replay the latest snapshot so the orb shows current state
            # immediately on connect / refresh.
            with _snapshot_lock:
                snap = dict(_snapshot)
            self._send_sse("update", snap)

            # Heartbeat keeps proxies from closing the connection during
            # quiet stretches; clients ignore comment lines.
            last_beat = time.monotonic()
            while True:
                try:
                    item = q.get(timeout=15.0)
                except queue.Empty:
                    item = None
                if item is None:
                    # heartbeat OR shutdown — distinguish by client list
                    with _clients_lock:
                        still_attached = q in _clients
                    if not still_attached:
                        break
                    try:
                        self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        break
                    last_beat = time.monotonic()
                    continue
                try:
                    self._send_sse(item["event"], item["data"])
                except (BrokenPipeError, ConnectionResetError, OSError):
                    break
        finally:
            with _clients_lock:
                if q in _clients:
                    _clients.remove(q)

    # ── helpers ─────────────────────────────────────────────────

    def _send_sse(self, event: str, data: dict) -> None:
        payload = f"event: {event}\ndata: {json.dumps(data)}\n\n"
        self.wfile.write(payload.encode("utf-8"))
        self.wfile.flush()

    def _send_text(self, code: int, msg: str) -> None:
        body = msg.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


# ── Public API ───────────────────────────────────────────────────────


def start(port: int = 7777, host: str = "127.0.0.1") -> str:
    """Spin up the server in a daemon thread. Returns the URL to open.
    Idempotent — calling twice returns the existing URL."""
    global _server, _server_thread, _server_port
    if _server is not None:
        return f"http://{host}:{_server_port}/"
    _server = ThreadingHTTPServer((host, port), _Handler)
    _server_port = _server.server_address[1]
    _server_thread = threading.Thread(
        target=_server.serve_forever, name="orb-sse", daemon=True,
    )
    _server_thread.start()
    return f"http://{host}:{_server_port}/"


def emit(
    state: Optional[str] = None,
    primary: Optional[str] = None,
    subtext: Optional[str] = None,
    secondary: Optional[str] = None,
    icon: Optional[str] = None,
    log: Optional[tuple[str, str] | dict] = None,
) -> None:
    """Push an `update` event to all connected browsers.

    Any field left as ``None`` is omitted from the payload so the
    browser keeps the previous value (partial updates). Pass empty
    string (``""``) to explicitly clear a field.

    ``subtext`` renders as a smaller italic line directly below
    ``primary`` — used to surface the assistant's spoken ack alongside
    a structured tool result.

    ``log`` accepts either ``(role, text)`` or ``{"role": ..., "text": ...}``
    and is appended to the on-page transcript.
    """
    payload: dict = {}
    if state is not None:     payload["state"]     = state
    if primary is not None:   payload["primary"]   = primary
    if subtext is not None:   payload["subtext"]   = subtext
    if secondary is not None: payload["secondary"] = secondary
    if icon is not None:      payload["icon"]      = icon
    if log is not None:
        if isinstance(log, tuple):
            payload["log"] = {"role": log[0], "text": log[1]}
        else:
            payload["log"] = log

    # Update snapshot with the sticky fields only (not `log`, which is
    # an append-only event).
    with _snapshot_lock:
        for k in ("state", "primary", "subtext", "secondary", "icon"):
            if k in payload:
                _snapshot[k] = payload[k]

    _broadcast("update", payload)


def blip() -> None:
    """One-shot radial burst — fires the tool-dispatch animation
    without changing the displayed text or state colors."""
    _broadcast("blip", {"t": time.time()})


def audio_level(samples_or_rms, source: str = "out") -> None:
    """Emit a live audio amplitude event so the orb's waveform reacts
    to actual audio. Throttled per source to ~35 Hz — extra calls are
    dropped silently, so the demo can call this from inside its tight
    per-chunk loops without worrying about flooding the SSE channel.

    Parameters
    ----------
    samples_or_rms : float | numpy array | sequence
        Either an RMS value already in [0, 1], or a raw float audio chunk
        (samples in [-1, 1]) whose RMS will be computed.
    source : {"in", "out"}
        ``"in"``  drives the orb during ``listening`` (user mic / wav).
        ``"out"`` drives it during ``speaking`` / ``tool_call`` /
        ``tool_result`` (assistant audio being played to speakers).
    """
    # Throttle BEFORE doing any numeric work — keeps the cost of a
    # dropped call to a single dict lookup.
    now = time.monotonic()
    with _level_lock:
        last = _level_last_emit.get(source, 0.0)
        if now - last < _LEVEL_MIN_INTERVAL:
            return
        _level_last_emit[source] = now

    if isinstance(samples_or_rms, (int, float)):
        rms = float(samples_or_rms)
    else:
        try:
            import numpy as _np  # lazy — keep stdlib-only at import time
            arr = _np.asarray(samples_or_rms, dtype=_np.float32)
            if arr.size == 0:
                return
            rms = float(_np.sqrt(_np.mean(arr * arr)))
        except Exception:
            return

    # Clip to a sane range; the browser scales 0..1 → visual amplitude.
    if rms < 0.0:   rms = 0.0
    elif rms > 1.0: rms = 1.0
    _broadcast("level", {"v": round(rms, 4), "s": source})


def stop() -> None:
    """Shutdown the server and drop all clients. Mostly for tests."""
    global _server, _server_thread, _server_port
    if _server is None:
        return
    # Wake every client so their loops exit cleanly.
    with _clients_lock:
        for q in _clients:
            q.put(None)
        _clients.clear()
    _server.shutdown()
    _server.server_close()
    _server = None
    _server_thread = None
    _server_port = None


# ── internals ────────────────────────────────────────────────────────


def _broadcast(event: str, data: dict) -> None:
    with _clients_lock:
        targets = list(_clients)
    for q in targets:
        try:
            q.put_nowait({"event": event, "data": data})
        except queue.Full:
            pass
