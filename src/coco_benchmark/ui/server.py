from __future__ import annotations

import json
import re
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path

from .report import ARTIFACTS, check_files, directories, report_data, timeline


def _page(snapshot=None) -> bytes:
    resources = files("coco_benchmark.ui")
    html = resources.joinpath("index.html").read_text("utf-8")
    html = html.replace("/*STYLE*/", resources.joinpath("style.css").read_text("utf-8"))
    html = html.replace("/*SCRIPT*/", resources.joinpath("viewer.js").read_text("utf-8"))
    encoded = json.dumps(snapshot, allow_nan=False).replace("<", "\\u003c")
    return html.replace("/*SNAPSHOT*/", encoded).encode()


def serve(root: Path, port: int) -> ThreadingHTTPServer:
    paths = directories(root)
    page = _page()

    @lru_cache(maxsize=2)
    def verified_report(path, signature):
        # An event drill-down can reuse the audit only while all evidence is unchanged.
        return report_data(path)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            host = f"127.0.0.1:{self.server.server_port}"
            if (
                self.headers.get("Host") != host
                or self.headers.get("Origin", "http://" + host) != "http://" + host
            ):
                self.send_error(403)
                return
            if self.path == "/":
                self.reply(page, "text/html")
                return
            if self.path == "/runs":
                self.reply(json.dumps([p.name for p in paths]).encode())
                return
            route = re.fullmatch(r"/run/(\d{1,9})(?:/events/(\d{1,12}))?", self.path)
            if not route or int(route[1]) >= len(paths):
                self.send_error(404)
                return
            path = paths[int(route[1])]
            try:
                check_files(path)
                signature = tuple(
                    (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                    for item in ARTIFACTS
                    if (path / item).is_file()
                    for stat in [(path / item).stat()]
                )
                data = verified_report(path, signature)
                if route[2] is not None:
                    attempt = data["rows"][int(route[2])]["attempt"]
                    data = timeline(path, attempt)[attempt]
                self.reply(json.dumps(data, ensure_ascii=False, allow_nan=False).encode())
            except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError):
                self.send_error(422, "Cannot read run evidence")

        def reply(self, data, mime="application/json"):
            self.send_response(200)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; connect-src 'self'; script-src 'unsafe-inline'; "
                "style-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'",
            )
            self.end_headers()
            self.wfile.write(data)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def view(root: Path, port: int, export: Path | None) -> None:
    if export:
        if export.suffix.lower() != ".html":
            raise ValueError("--export requires a new .html file")
        snapshot = []
        for path in directories(root):
            data = report_data(path)
            if data["status"] != "invalid":
                data["events"] = timeline(path)
            snapshot.append(data)
        page = _page(snapshot)
        with export.open("xb") as output:
            output.write(page)
        print(export)
        return
    if not 0 <= port <= 65535:
        raise ValueError("port must be between 0 and 65535")
    with serve(root, port) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
