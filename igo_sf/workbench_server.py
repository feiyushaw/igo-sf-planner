"""Zero-dependency Python HTTP server serving the 1:1 Autonomous Driving Workbench UI."""

import errno
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from typing import Any, Dict, Tuple
from urllib.parse import parse_qs, urlparse

from .prng import clamp
from .workbench import WorkbenchEngine

UI_HTML_PATH = Path(__file__).resolve().parent / "workbench_ui.html"
UI_JS_PATH = Path(__file__).resolve().parent / "workbench_client.js"
ORIG_HTML_PATH = Path(__file__).resolve().parent.parent / "自动驾驶避障试验台.html"


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class WorkbenchServerState:
    """Thread-safe holder around WorkbenchEngine."""

    def __init__(self, preset_index: int = 0) -> None:
        self.lock = threading.Lock()
        self.engine = WorkbenchEngine(preset_index=preset_index)


def _json_response(obj: Any, status: int = HTTPStatus.OK) -> Tuple[int, str, bytes]:
    body = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return int(status), "application/json; charset=utf-8", body


def dispatch_request(
    state: WorkbenchServerState,
    method: str,
    raw_path: str,
    body: Dict[str, Any],
) -> Tuple[int, str, bytes]:
    """Pure HTTP route dispatcher for GET/POST endpoints (also directly testable in-process)."""
    parsed = urlparse(raw_path)
    path = parsed.path
    try:
        if method == "GET":
            if path in ("/", "/index.html"):
                if not UI_HTML_PATH.exists():
                    return _json_response({"error": "workbench_ui.html not found"}, HTTPStatus.NOT_FOUND)
                return int(HTTPStatus.OK), "text/html; charset=utf-8", UI_HTML_PATH.read_bytes()
            if path == "/workbench_client.js":
                if not UI_JS_PATH.exists():
                    return _json_response({"error": "workbench_client.js not found"}, HTTPStatus.NOT_FOUND)
                return int(HTTPStatus.OK), "application/javascript; charset=utf-8", UI_JS_PATH.read_bytes()
            if path == "/original":
                if not ORIG_HTML_PATH.exists():
                    # Root HTML is intentionally untracked on main; redirect to hosted standalone Pages demo.
                    body = (
                        '<!doctype html><html><head>'
                        '<meta http-equiv="refresh" content="0;url=https://feiyushaw.github.io/igo-sf-planner/">'
                        '</head><body>Redirecting to standalone demo: '
                        '<a href="https://feiyushaw.github.io/igo-sf-planner/">https://feiyushaw.github.io/igo-sf-planner/</a>'
                        '</body></html>'
                    ).encode("utf-8")
                    return int(HTTPStatus.OK), "text/html; charset=utf-8", body
                html_text = ORIG_HTML_PATH.read_text(encoding="utf-8")
                switch_pill = (
                    '<a href="/" onclick="this.href=\'/\';if(location.hash)this.href=\'/\'+location.hash;" '
                    'style="position:fixed;right:12px;bottom:10px;z-index:9999;background:#0f766e;color:#fff;'
                    'padding:5px 11px;border-radius:14px;font:bold 11px sans-serif;text-decoration:none;'
                    'box-shadow:0 2px 8px rgba(0,0,0,0.28);">← 切回 Python 增强版 (路线1+2)</a>\n</body>'
                )
                html_text = html_text.replace("</body>", switch_pill, 1)
                return int(HTTPStatus.OK), "text/html; charset=utf-8", html_text.encode("utf-8")
            if path == "/api/init":
                qs = parse_qs(parsed.query)
                with state.lock:
                    if "preset" in qs:
                        try:
                            state.engine.load_preset(int(qs["preset"][0]))
                        except (ValueError, TypeError):
                            pass
                    payload = state.engine.serialize_state(include_meta=True, since_seq=-1)
                return _json_response(payload)
            if path == "/api/state":
                qs = parse_qs(parsed.query)
                since_seq = int(qs.get("sinceSeq", ["-1"])[0])
                with state.lock:
                    payload = state.engine.serialize_state(include_meta=False, since_seq=since_seq)
                return _json_response(payload)
            if path == "/api/plan_packet":
                with state.lock:
                    payload = state.engine.get_plan_packet()
                return _json_response(payload)
            if path == "/api/health":
                return _json_response({"ok": True})
            return _json_response({"error": f"Unknown GET route: {path}"}, HTTPStatus.NOT_FOUND)

        if method == "POST":
            with state.lock:
                eng = state.engine
                since_seq = int(body.get("sinceSeq", -1))
                if path == "/api/step":
                    n_steps = int(clamp(int(body.get("steps", 4)), 1, 60))
                    ef = body.get("extForce")
                    if ef and isinstance(ef, dict):
                        eng.set_ext_force(
                            float(ef.get("fx", 0.0)),
                            float(ef.get("fy", 0.0)),
                            float(ef.get("mag", 0.0)),
                            float(ef.get("angle", 0.0)),
                        )
                    else:
                        eng.clear_ext_force()
                    eng.step_many(n_steps)
                    payload = eng.serialize_state(include_meta=False, since_seq=since_seq)
                elif path == "/api/preset":
                    eng.load_preset(int(body.get("index", 0)))
                    payload = eng.serialize_state(include_meta=False, since_seq=-1)
                elif path == "/api/ctrl":
                    eng.select_controller(str(body.get("ctrl", "multi_sat_fwd")))
                    eng.rt["ctrlOut"] = eng._eval_ego_ctrl(eng.rt["obs"])
                    eng.rt["cmdVal"] = [eng.rt["ctrlOut"]["jCmd"], eng.rt["ctrlOut"]["u"]]
                    payload = eng.serialize_state(include_meta=False, since_seq=-1)
                elif path == "/api/param":
                    key = str(body.get("key", ""))
                    val = body.get("val")
                    force_reset = bool(body.get("reset", False))
                    did_reset = eng.set_param(key, val)
                    if force_reset and not did_reset:
                        eng.reset_realtime_simulation(preserve_auto=True)
                        did_reset = True
                    payload = eng.serialize_state(include_meta=False, since_seq=-1 if did_reset else since_seq)
                    payload["didReset"] = did_reset
                elif path == "/api/road":
                    eng.set_road_type(str(body.get("roadType", "straight")))
                    payload = eng.serialize_state(include_meta=False, since_seq=since_seq)
                elif path == "/api/reset":
                    eng.reset_realtime_simulation(preserve_auto=bool(body.get("preserveAuto", True)))
                    payload = eng.serialize_state(include_meta=False, since_seq=-1)
                elif path == "/api/obs/add":
                    s_val = float(body.get("s", eng.rt["s"][0] + float(body.get("ds", 28.0))))
                    eng.add_obstacle(
                        s_val,
                        float(body.get("l", 0.0)),
                        float(body.get("yawDeg", 0.0)),
                        float(body.get("len", 4.6)),
                        float(body.get("wid", 2.0)),
                        str(body.get("kind", "custom")),
                    )
                    payload = eng.serialize_state(include_meta=False, since_seq=since_seq)
                elif path == "/api/obs/click":
                    eng.click_add_obstacle(
                        float(body.get("wx", 0.0)),
                        float(body.get("wy", 0.0)),
                        float(body.get("yawDeg", 0.0)),
                        float(body.get("len", 4.6)),
                        float(body.get("wid", 2.0)),
                    )
                    payload = eng.serialize_state(include_meta=False, since_seq=since_seq)
                elif path == "/api/obs/delete":
                    removed_id = eng.delete_obstacle_near(
                        float(body.get("wx", 0.0)),
                        float(body.get("wy", 0.0)),
                        max_dist=float(body.get("maxDist", 4.2)),
                    )
                    payload = eng.serialize_state(include_meta=False, since_seq=since_seq)
                    payload["removedId"] = removed_id
                elif path == "/api/obs/sudden":
                    eng.add_sudden_obstacle()
                    payload = eng.serialize_state(include_meta=False, since_seq=since_seq)
                elif path == "/api/obs/roadblock":
                    eng.add_roadblock()
                    payload = eng.serialize_state(include_meta=False, since_seq=since_seq)
                elif path == "/api/obs/dynamic":
                    eng.add_dynamic_cutin_car()
                    payload = eng.serialize_state(include_meta=False, since_seq=since_seq)
                elif path == "/api/obs/random":
                    eng.spawn_random_obstacle(eng.rt["s"][0] + 24.0 + eng.ad_obs_state["rng"]() * 18.0)
                    payload = eng.serialize_state(include_meta=False, since_seq=since_seq)
                elif path == "/api/obs/clear":
                    eng.clear_obstacles()
                    payload = eng.serialize_state(include_meta=False, since_seq=since_seq)
                elif path == "/api/obs/auto":
                    eng.set_auto_spawn(bool(body.get("autoSpawn", True)))
                    payload = eng.serialize_state(include_meta=False, since_seq=since_seq)
                elif path == "/api/obs/margin":
                    eng.set_obs_safe_margin(float(body.get("margin", 0.65)))
                    payload = eng.serialize_state(include_meta=False, since_seq=since_seq)
                elif path == "/api/force":
                    ef = body.get("extForce")
                    if ef and isinstance(ef, dict):
                        eng.set_ext_force(
                            float(ef.get("fx", 0.0)),
                            float(ef.get("fy", 0.0)),
                            float(ef.get("mag", 0.0)),
                            float(ef.get("angle", 0.0)),
                        )
                    else:
                        eng.clear_ext_force()
                    payload = eng.serialize_state(include_meta=False, since_seq=since_seq)
                elif path == "/api/kick":
                    eng.kick()
                    payload = eng.serialize_state(include_meta=False, since_seq=since_seq)
                else:
                    return _json_response({"error": f"Unknown POST route: {path}"}, HTTPStatus.NOT_FOUND)
            return _json_response(payload)

        return _json_response({"error": f"Unsupported method: {method}"}, HTTPStatus.METHOD_NOT_ALLOWED)
    except Exception as exc:
        return _json_response({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    preset_index: int = 0,
    terminal_mode: int = 0,
) -> Tuple[ThreadingHTTPServer, WorkbenchServerState]:
    state = WorkbenchServerState(preset_index=preset_index)
    if terminal_mode > 0:
        state.engine.set_param("igo_terminal_mode", terminal_mode)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            pass

        def _write_reply(self, status: int, content_type: str, data: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _read_json_body(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8")) if raw else {}

        def do_GET(self) -> None:
            status, ctype, data = dispatch_request(state, "GET", self.path, {})
            self._write_reply(status, ctype, data)

        def do_POST(self) -> None:
            try:
                body = self._read_json_body()
            except Exception as exc:
                status, ctype, data = _json_response({"error": f"Invalid JSON: {exc}"}, HTTPStatus.BAD_REQUEST)
                self._write_reply(status, ctype, data)
                return
            status, ctype, data = dispatch_request(state, "POST", self.path, body)
            self._write_reply(status, ctype, data)

    server = ReusableThreadingHTTPServer((host, port), Handler)
    return server, state


def serve_workbench(
    host: str = "127.0.0.1",
    port: int = 8765,
    preset_index: int = 0,
    terminal_mode: int = 0,
) -> None:
    server = None
    bound_port = port
    last_err = None
    candidates = [port] if port == 0 else list(range(port, port + 20))
    for p in candidates:
        try:
            server, _ = create_server(host=host, port=p, preset_index=preset_index, terminal_mode=terminal_mode)
            bound_port = server.server_address[1]
            break
        except OSError as exc:
            if exc.errno == errno.EADDRINUSE:
                last_err = exc
                continue
            raise
    if server is None:
        raise OSError(f"Ports {port}..{port + 19} are all in use") from last_err
    if port != 0 and bound_port != port:
        print(f"[IGO Workbench Python Server] Port {port} is already in use; automatically switched to {bound_port}.")
    url = f"http://{host}:{bound_port}/"
    print(f"[IGO Workbench Python Server] Listening on {url} (preset #{preset_index}, terminal_mode={terminal_mode})")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down workbench server.")
    finally:
        server.server_close()
