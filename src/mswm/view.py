"""Serve the viewer from this machine only, and open it in the browser.

The viewer is plain files under viewer/. Its data comes from the run's own export
folder, outputs/local/viewer, served at ./data. The server listens on 127.0.0.1, so
nothing is reachable from another computer.
"""
from __future__ import annotations

import functools
import http.server
import threading
import webbrowser
from pathlib import Path

from mswm.errors import PipelineError

VIEWER_DIR = Path(__file__).resolve().parents[2] / "viewer"
HOST = "127.0.0.1"
PORT = 5280


class _Handler(http.server.SimpleHTTPRequestHandler):
    data_dir: Path = Path(".")

    def translate_path(self, path: str) -> str:
        clean = path.split("?", 1)[0].split("#", 1)[0]
        if clean.startswith("/data/"):
            rel = clean[len("/data/"):]
            target = (self.data_dir / rel).resolve()
            if self.data_dir.resolve() not in target.parents and target != self.data_dir.resolve():
                return str(self.data_dir / "__nothing__")
            return str(target)
        return super().translate_path(path)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *args) -> None:  # quiet: one line per request is noise here
        pass


def serve(data_dir: Path, port: int = PORT, open_browser: bool = True, log=print) -> None:
    data_dir = Path(data_dir)
    if not (data_dir / "index.json").is_file():
        raise PipelineError(f"nothing to show yet in {data_dir}. run the pipeline first")
    if not (VIEWER_DIR / "index.html").is_file():
        raise PipelineError(f"the viewer is missing: {VIEWER_DIR}")
    handler = functools.partial(type("Handler", (_Handler,), {"data_dir": data_dir}), directory=str(VIEWER_DIR))
    for attempt in range(10):
        try:
            server = http.server.ThreadingHTTPServer((HOST, port + attempt), handler)
            break
        except OSError:
            continue
    else:
        raise PipelineError(f"no free port from {port} to {port + 9}")
    url = f"http://{HOST}:{server.server_address[1]}/"
    log(f"viewer    {url}  (this machine only. ctrl+c stops it)")
    if open_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
