"""Run the quickstart on loopback, or export a self-contained recorded preview."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from typing import TYPE_CHECKING
import json
from urllib.parse import parse_qs, urlsplit
import webbrowser

from .delayed_reward import MAX_EPISODES, MAX_WAIT, Settings, compare

if TYPE_CHECKING:
    from pathlib import Path

    from .delayed_reward import Report


def _json(value: object) -> str:
    return json.dumps(value, allow_nan=False, separators=(",", ":"))


def _page(recorded: list[Report] | None = None) -> str:
    assets = files(__package__).joinpath("assets")  # type: ignore[arg-type]  # as this module is one of a package
    return (assets.joinpath("index.html").read_text(encoding="utf-8")
            .replace("/* STYLES */", assets.joinpath("playground.css").read_text(encoding="utf-8"))
            .replace("/* SCRIPT */", assets.joinpath("playground.js").read_text(encoding="utf-8"))
            .replace("/* RECORDINGS */", _json(recorded)))


def export(path: Path) -> None:
    """Embed real CPU runs for every delay, with curves that can be inspected offline."""
    runs = [compare(Settings(delay=delay, episodes=MAX_EPISODES)) for delay in range(MAX_WAIT + 1)]
    for report in runs:
        del report["training_seconds"]  # type: ignore[misc]  # how long a recorded run took tells nothing
    with path.open("x", encoding="utf-8") as output:
        output.write(_page(runs))


def _settings(query: str) -> Settings:
    fields = {"delay": int, "episodes": int, "trace_decay": float, "seed": int}
    raw = parse_qs(query, strict_parsing=True, max_num_fields=len(fields), keep_blank_values=True)
    if set(raw) != fields.keys() or any(len(values) != 1 for values in raw.values()):
        raise ValueError("supply one delay, trial count, trace decay, and first seed")
    return Settings(**{field: convert(raw[field][0]) for field, convert in fields.items()})


class _Server(ThreadingHTTPServer):
    """The playground's server, with the address it is reached by."""

    address: str


def serve(*, open_browser: bool) -> None:
    page = _page().encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        server: _Server

        def do_GET(self) -> None:
            if self.headers.get("Host") != self.server.address:
                self._reply(HTTPStatus.FORBIDDEN, b"Use the local address printed by Elisa Learn.", "text/plain")
                return
            route = urlsplit(self.path)
            if route.path == "/":
                self._reply(HTTPStatus.OK, page, "text/html")
            elif route.path == "/run" and self.headers.get("Sec-Fetch-Site") in (None, "same-origin"):
                self._run(route.query)
            else:
                self._reply(HTTPStatus.NOT_FOUND, b"Page not found.", "text/plain")

        def _run(self, query: str) -> None:
            try:
                result = compare(_settings(query))
            except ValueError as error:
                self._reply(HTTPStatus.BAD_REQUEST, _json({"error": str(error)}).encode(), "application/json")
            except (OSError, RuntimeError) as error:
                self._reply(HTTPStatus.SERVICE_UNAVAILABLE, _json({"error": str(error)}).encode(), "application/json")
            else:
                self._reply(HTTPStatus.OK, _json(result).encode(), "application/json")

        def _reply(self, status: HTTPStatus, content: bytes, mime_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", f"{mime_type}; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; "
                             "style-src 'unsafe-inline'; img-src data:; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, format: str, *args: object) -> None:
            pass

    with _Server(("127.0.0.1", 0), Handler) as server:
        server.address = f"127.0.0.1:{server.server_port}"
        url = f"http://{server.address}/"
        print(f"Elisa Learn playground at {url} · Ctrl+C to stop", flush=True)
        if open_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
