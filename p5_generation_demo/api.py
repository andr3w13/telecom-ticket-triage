"""Локальный HTTP API и интерфейс оператора. Запросы не сохраняются."""

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from time import perf_counter

from pydantic import ValidationError

from .pipeline import Pipeline
from .utils import ROOT


class Handler(BaseHTTPRequestHandler):
    def send(self, status, payload, mime="application/json"):
        if isinstance(payload, dict):
            payload = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path == "/":
            self.send(200, (ROOT / "index.html").read_bytes(), "text/html")
        elif self.path == "/examples":
            self.send(200, (ROOT / "examples.json").read_bytes())
        elif self.path == "/health":
            service = self.server.service
            self.send(200, {"articles": len(service.search.index.articles),
                            "mode": service.mode if service.use_models else "retrieval",
                            "generator": service.generator.llm.name})
        else:
            self.send(404, {"error": "Страница не найдена."})

    def do_POST(self):
        if self.path not in {"/predict", "/triage"}:
            return self.send(404, {"error": "Метод не найден."})
        if self.headers.get_content_type() != "application/json":
            return self.send(415, {"error": "Ожидается application/json."})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 524288:
                return self.send(413, {"error": "Проверьте размер запроса."})
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise ValueError
            start = perf_counter()
            result = self.server.service.run(body.get("text"), body.get("context"))
            result["latency_ms"] = round((perf_counter() - start) * 1000, 1)
            self.send(200, result)
        except (ValueError, ValidationError):
            self.send(422, {"error": "Проверьте текст и контекст. Допустимые роли agent и client."})
        except Exception as exc:
            self.send(500, {"error": f"Ошибка обработки ({type(exc).__name__}). Проверьте зависимости и веса."})

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--mode", choices=["main", "quality", "balanced", "fast"], default="main")
    parser.add_argument("--retrieval-only", action="store_true")
    options = parser.parse_args()
    with HTTPServer(("127.0.0.1", options.port), Handler) as server:
        server.service = Pipeline(mode=options.mode, use_models=not options.retrieval_only)
        print(f"Демо http://127.0.0.1:{options.port}   Остановка Ctrl+C")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
