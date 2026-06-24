from __future__ import annotations

import argparse
import json
import mimetypes
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from datetime import datetime


BASE_DIR = Path(__file__).resolve().parent
HTML_PATH = BASE_DIR / "test_ollama.html"
OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"
SAVES_DIR = BASE_DIR / "ollama_dialog_saves"


class Handler(BaseHTTPRequestHandler):
    server_version = "TestOllamaServer/1.0"

    def log_message(self, format: str, *args: object) -> None:
        print(f"{self.address_string()} - {format % args}")

    def send_bytes(self, status: int, data: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, status: int, data: object) -> None:
        self.send_bytes(status, json.dumps(data).encode("utf-8"), "application/json")

    def do_GET(self) -> None:
        if self.path == "/api/health":
            try:
                with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=5) as response:
                    data = json.loads(response.read().decode("utf-8"))
                self.send_json(200, {"ok": True, "ollama": data})
            except Exception as exc:
                self.send_json(502, {"ok": False, "error": str(exc)})
            return

        if self.path in {"/", "/test_ollama.html"}:
            data = HTML_PATH.read_bytes()
            content_type = mimetypes.guess_type(str(HTML_PATH))[0] or "text/html"
            self.send_bytes(200, data, content_type)
            return

        self.send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path == "/api/save-dialogs":
            self.save_dialogs()
            return

        if self.path != "/api/chat":
            self.send_json(404, {"error": "not found"})
            return

        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        request = urllib.request.Request(
            OLLAMA_CHAT_URL,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                data = response.read()
                content_type = response.headers.get("Content-Type", "application/json")
        except urllib.error.URLError as exc:
            self.send_json(
                502,
                {
                    "error": "Could not reach Ollama",
                    "detail": str(exc),
                    "hint": "Start Ollama first, then reload this page.",
                },
            )
            return

        self.send_bytes(200, data, content_type)

    def save_dialogs(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        try:
            payload = json.loads(body.decode("utf-8"))
        except json.JSONDecodeError as exc:
            self.send_json(400, {"ok": False, "error": f"Invalid JSON: {exc}"})
            return

        stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        SAVES_DIR.mkdir(parents=True, exist_ok=True)
        path = SAVES_DIR / f"ollama_dialogs_{stamp}.json"
        payload.setdefault("saved_at", datetime.now().astimezone().isoformat(timespec="milliseconds"))
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        self.send_json(200, {"ok": True, "path": str(path)})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Serve test_ollama.html with an Ollama proxy.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Open http://{args.host}:{args.port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
