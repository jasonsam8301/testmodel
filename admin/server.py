"""Local administration API and dashboard for Testmodel 1.0."""
import argparse
import inspect
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from .providers import probe, providers
from .store import Store, StoreError

PROJECT = Path(__file__).resolve().parents[1]
ASSETS = {
    "/": (PROJECT / "admin/index.html", "text/html; charset=utf-8"),
    "/report.docx": (PROJECT / "docs/企業模型平台與驗收報告.docx",
                     "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
}
STORE_ROUTES = {
    "/api/policy": "set_policy", "/api/service": "upsert_service",
    "/api/quote": "quote", "/api/reserve": "reserve", "/api/settle": "settle",
    "/api/cancel": "cancel",
}
MAX_BODY = 256 * 1024


def read_object(raw):
    def reject_constant(name):
        raise ValueError("JSON 不能包含非有限數字。")
    obj = json.loads(raw, parse_constant=reject_constant)
    if not isinstance(obj, dict):
        raise ValueError("請傳送 JSON 物件。")
    return obj


class Handler(BaseHTTPRequestHandler):
    server_version = "TestmodelAdmin/1.0"
    sys_version = ""

    def send_bytes(self, status, data, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; base-uri 'none'; frame-ancestors 'none'; form-action 'self'")
        self.end_headers()
        self.wfile.write(data)

    def reply(self, status, body):
        self.send_bytes(status, json.dumps(body, ensure_ascii=False, allow_nan=False).encode(),
                        "application/json; charset=utf-8")

    def local_request(self):
        hosts = self.headers.get_all("Host", [])
        if len(hosts) != 1 or hosts[0] not in self.server.hosts:
            self.reply(403, {"error": "僅允許本機管理網址。"})
            return False
        origins = self.headers.get_all("Origin", [])
        if origins and origins != ["http://" + hosts[0]]:
            self.reply(403, {"error": "僅允許管理頁面的同來源請求。"})
            return False
        return True

    def do_GET(self):
        if not self.local_request():
            return
        route = urlsplit(self.path).path
        if route == "/api/state":
            state = self.server.store.snapshot()
            state["providers"] = providers()
            state["report_available"] = ASSETS["/report.docx"][0].is_file()
            self.reply(200, state)
        elif route in ASSETS:
            path, content_type = ASSETS[route]
            if not path.is_file():
                self.reply(404, {"error": "這個部署尚未附上私有驗收報告。"})
                return
            self.send_bytes(200, path.read_bytes(), content_type)
        else:
            self.reply(404, {"error": "找不到這個資源。"})

    def do_POST(self):
        if not self.local_request():
            return
        if self.headers.get("X-Testmodel-Admin") != "1" or self.headers.get_content_type() != "application/json":
            self.reply(403, {"error": "請從管理面板或同來源的 JSON 客戶端提交。"})
            return
        route = urlsplit(self.path).path
        if route not in STORE_ROUTES and route not in {"/api/probe", "/api/infer"}:
            self.reply(404, {"error": "找不到這個操作。"})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_BODY:
                self.reply(413, {"error": "請求內容為空或超過大小上限。"})
                return
            args = read_object(self.rfile.read(size))
            if route == "/api/probe":
                action = probe
            elif route == "/api/infer":
                # Load the optional model SDK only when the operator submits a request.
                from functools import partial
                from .inference import infer_once
                action = partial(infer_once, self.server.store)
            else:
                action = getattr(self.server.store, STORE_ROUTES[route])
            try:
                inspect.signature(action).bind(**args)
            except TypeError as exc:
                raise ValueError("提交欄位缺漏或名稱有誤。") from exc
            result = action(**args)
            self.reply(200, result)
        except (ValueError, StoreError) as exc:
            self.reply(400, {"error": str(exc)})
        except Exception:
            self.reply(503, {"error": "服務暫時無法執行。請檢查後端依賴、帳本和供應商狀態。"})


def serve(db_path, port):
    if not 0 <= port <= 65535:
        raise ValueError("無效的連接埠。")
    db_path = db_path.expanduser()
    db_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    store = Store(db_path)
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        actual_port = server.server_port
        server.store = store
        server.hosts = {f"127.0.0.1:{actual_port}", f"localhost:{actual_port}"}
        print(f"Testmodel 1.0 管理面板 http://127.0.0.1:{actual_port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    state_home = Path(os.getenv("XDG_STATE_HOME", Path.home() / ".local/state"))
    parser.add_argument("--database", type=Path, default=state_home / "testmodel/admin.sqlite")
    parser.add_argument("--port", type=int, default=8765)
    options = parser.parse_args()
    serve(options.database, options.port)
