"""Локальный HTTP API и интерфейс оператора. Запросы не сохраняются."""

import argparse
from base64 import b64encode
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from time import perf_counter

from pydantic import ValidationError

from .batch import prepare, process_one, summarize
from .excel import workbook
from .pipeline import Pipeline
from .utils import ROOT


GOLD_FILE = ROOT.parent / "data" / "processed" / "gold.jsonl"


def test_records(limit=None):
    """Читает эталонную выборку Gold в исходном порядке."""
    if not GOLD_FILE.is_file():
        raise ValueError("Файл data/processed/gold.jsonl не найден. Выберите загрузку файлов.")
    with GOLD_FILE.open(encoding="utf-8-sig") as file:
        lines = [line for line in file if line.strip()]
    if limit is None:
        return len(lines)
    if type(limit) is not int or not 1 <= limit <= len(lines):
        raise ValueError(f"Введите целое число обращений от 1 до {len(lines)}.")
    return [json.loads(line) for line in lines[:limit]]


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
        elif self.path == "/batch.js":
            self.send(200, (ROOT / "batch.js").read_bytes(), "text/javascript")
        elif self.path == "/examples":
            self.send(200, (ROOT / "examples.json").read_bytes())
        elif self.path == "/health":
            service = self.server.service
            try:
                test_count = test_records()
            except (ValueError, OSError):
                test_count = 0
            self.send(200, {"articles": len(service.search.index.articles),
                            "test_count": test_count,
                            "search": service.search.index.cfg["method"],
                            "mode": service.mode if service.use_models else "retrieval",
                            "generator": service.generator.llm.name})
        else:
            self.send(404, {"error": "Страница не найдена."})

    def batch(self, body):
        try:
            use_gold = isinstance(body, dict) and "test_count" in body
            if use_gold:
                if "records" in body or "answers" in body:
                    raise ValueError("Выберите один источник данных.")
                body = test_records(body["test_count"])
            items, extra = prepare(body)
        except OSError:
            return self.send(422, {"error": "Не удалось прочитать тестовую выборку."})
        except ValueError as exc:
            return self.send(422, {"error": str(exc)})
        stream = self.path == "/batch/stream"
        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

        def emit(event):
            line = json.dumps(event, ensure_ascii=False, allow_nan=False)
            self.wfile.write((line + "\n").encode())
            self.wfile.flush()

        rows = []
        service = self.server.service
        try:
            for item in items:
                rows.append(process_one(service, *item))
                if stream:
                    emit({"done": len(rows)})
            report = summarize(rows, extra)
            report["configuration"] = {
                "source": "data/processed/gold.jsonl" if use_gold else "upload",
                "mode": service.mode if service.use_models else "retrieval",
                "search": service.search.index.cfg["method"],
                "generator": service.generator.llm.name,
            }
            if stream:
                emit({"report": report, "xlsx": b64encode(workbook(report)).decode()})
            else:
                self.send(200, report)
        except ConnectionError:
            return
        except Exception as exc:
            error = {"error": f"Ошибка формирования отчёта ({type(exc).__name__})."}
            if stream:
                emit(error)
            else:
                self.send(500, error)

    def do_POST(self):
        is_batch = self.path in {"/batch", "/batch/stream"}
        if not is_batch and self.path not in {"/predict", "/triage"}:
            return self.send(404, {"error": "Метод не найден."})
        if self.headers.get_content_type() != "application/json":
            return self.send(415, {"error": "Ожидается application/json."})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= (32 * 1024**2 if is_batch else 524288):
                return self.send(413, {"error": "Проверьте размер запроса."})
            body = json.loads(self.rfile.read(size))
            if is_batch:
                return self.batch(body)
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
    parser.add_argument("--bm25", action="store_true",
                        help="Поиск BM25 без загрузки BGE с сохранением классификации и маршрутизации")
    options = parser.parse_args()
    with HTTPServer(("127.0.0.1", options.port), Handler) as server:
        server.service = Pipeline(mode=options.mode, use_models=not options.retrieval_only, bm25=options.bm25)
        print(f"Демо http://127.0.0.1:{options.port}   Остановка Ctrl+C", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
