"""Dependency-free static server and same-origin proxy for the return UI."""

from __future__ import annotations

from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from time import perf_counter

from observability.config import configure_logging
from observability.events import log_event


_LOGGER = logging.getLogger(__name__)


FRONTEND_DIR = Path(__file__).resolve().parent
BACKEND_URL = os.environ.get("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
HOST = os.environ.get("FRONTEND_HOST", "127.0.0.1")
PORT = int(os.environ.get("FRONTEND_PORT", "4173"))
FORWARDED_HEADERS = ("Accept", "Authorization", "Content-Type", "Idempotency-Key", "X-Request-ID")


class ReturnDeskHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(FRONTEND_DIR), **kwargs)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_request(self, code="-", size="-") -> None:
        try:
            status_code = int(code)
        except (TypeError, ValueError):
            status_code = None
        log_event(
            _LOGGER,
            "frontend.http.completed",
            level=logging.ERROR if status_code is not None and status_code >= 500 else logging.INFO,
            method=self.command,
            path=urlsplit(self.path).path,
            status_code=status_code,
            response_size=size if str(size).isdigit() else None,
        )

    def log_message(self, format, *args) -> None:
        # log_request emits the structured access event without the client IP.
        return

    def log_error(self, format, *args) -> None:
        log_event(
            _LOGGER,
            "frontend.http.error",
            level=logging.WARNING,
            method=self.command,
            path=urlsplit(self.path).path,
        )

    def do_GET(self) -> None:
        if self._is_api_request():
            self._proxy_api_request()
            return
        super().do_GET()

    def do_POST(self) -> None:
        if not self._is_api_request():
            self.send_error(404, "Unknown endpoint")
            return
        self._proxy_api_request()

    def _is_api_request(self) -> bool:
        path = urlsplit(self.path).path
        return path == "/api" or path.startswith("/api/")

    def _proxy_api_request(self) -> None:
        started = perf_counter()
        parsed = urlsplit(self.path)
        upstream_path = parsed.path[4:] or "/"
        target = f"{BACKEND_URL}{upstream_path}"
        if parsed.query:
            target = f"{target}?{parsed.query}"

        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length else None
        headers = {
            name: self.headers[name]
            for name in FORWARDED_HEADERS
            if self.headers.get(name) is not None
        }
        request = Request(target, data=body, headers=headers, method=self.command)

        request_id = None
        try:
            with urlopen(request, timeout=90) as upstream:
                status = upstream.status
                content_type = upstream.headers.get("Content-Type", "application/json")
                request_id = upstream.headers.get("X-Request-ID")
                response_body = upstream.read()
        except HTTPError as exc:
            status = exc.code
            content_type = exc.headers.get("Content-Type", "application/json")
            request_id = exc.headers.get("X-Request-ID")
            response_body = exc.read()
        except (URLError, TimeoutError, OSError) as exc:
            log_event(
                _LOGGER,
                "frontend.proxy.failed",
                level=logging.ERROR,
                method=self.command,
                path=parsed.path,
                error_type=exc.__class__.__name__,
                duration_ms=round((perf_counter() - started) * 1000, 2),
            )
            self._write_json(
                502,
                {"detail": "Backend unavailable. Check BACKEND_URL and the backend process."},
            )
            return

        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(response_body)))
        if request_id:
            self.send_header("X-Request-ID", request_id)
        self.end_headers()
        self.wfile.write(response_body)
        log_event(
            _LOGGER,
            "frontend.proxy.completed",
            level=logging.WARNING if status >= 400 else logging.INFO,
            method=self.command,
            path=parsed.path,
            trace_id=request_id,
            status_code=status,
            duration_ms=round((perf_counter() - started) * 1000, 2),
        )

    def _write_json(self, status: int, payload: dict) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    configure_logging()
    server = ThreadingHTTPServer((HOST, PORT), ReturnDeskHandler)
    log_event(_LOGGER, "frontend.server.started", host=HOST, port=PORT)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
