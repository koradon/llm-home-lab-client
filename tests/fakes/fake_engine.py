"""Process fake for engine children. Stands in for llama-server and splash in tests.

It is a stdlib HTTP server with the endpoint shapes the node reads. It never loads a model.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

SLOW_FOREVER_S = 3600.0


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", default="")
    parser.add_argument("--slots", type=int, default=4)
    parser.add_argument("--busy", type=int, default=0)
    parser.add_argument("--ready-path", default="/health")
    parser.add_argument("--ready-after", type=float, default=0.0)
    parser.add_argument("--slow-model", default=None)
    parser.add_argument("--status-model", default=None)
    parser.add_argument("--grandchild-pid-file", default=None)
    parser.add_argument("--grandchild-serves", action="store_true")
    parser.add_argument("--ignore-term", action="store_true")
    parser.add_argument("--exit-after", type=float, default=None)
    parser.add_argument("--crash-once-file", default=None)
    return parser.parse_args(argv)


def _schedule_exit(args: argparse.Namespace) -> None:
    if args.exit_after is None:
        return
    if args.crash_once_file is not None:
        marker = args.crash_once_file
        if os.path.exists(marker):
            return
        with open(marker, "w", encoding="utf-8") as handle:
            handle.write("crashed")
    threading.Timer(args.exit_after, lambda: os._exit(3)).start()


def _spawn_grandchild(path: str, serve_port: int | None) -> None:
    """Start a child that outlives its parent. With ``serve_port`` it serves that port itself."""
    if serve_port is None:
        argv = [sys.executable, "-c", f"import time; time.sleep({SLOW_FOREVER_S})"]
    else:
        argv = [sys.executable, os.path.abspath(__file__), "--port", str(serve_port)]
    child = subprocess.Popen(argv)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(str(child.pid))


def _make_handler(args: argparse.Namespace, started: float) -> type[BaseHTTPRequestHandler]:
    never_ready = args.slow_model is not None and args.model == args.slow_model

    def is_ready() -> bool:
        if never_ready:
            return False
        return bool(time.monotonic() - started >= args.ready_after)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *params: Any) -> None:  # noqa: A002
            return

        def _reply(self, code: int, body: Any) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _echo(self) -> dict[str, Any]:
            return {
                "host": self.headers.get("Host"),
                "path": self.path,
                "authorization": self.headers.get("Authorization"),
            }

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == args.ready_path:
                ready = is_ready()
                self._reply(200 if ready else 503, {"status": "ok" if ready else "loading"})
            elif path == "/status":
                self._reply(200, {"model": args.status_model})
            elif path == "/slots":
                slots = [{"id": i, "is_processing": i < args.busy} for i in range(args.slots)]
                self._reply(200, slots)
            elif path == "/props":
                self._reply(200, {**self._echo(), "total_slots": args.slots})
            else:
                self._reply(404, {"error": {"code": "not_found", "message": path}})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length).decode(errors="replace")
            self._reply(200, {**self._echo(), "body": body})

    return Handler


def main(argv: list[str] | None = None) -> None:
    args = _parse(argv)
    if args.ignore_term:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    if args.grandchild_pid_file is not None and args.grandchild_serves:
        _spawn_grandchild(args.grandchild_pid_file, serve_port=args.port)
        _schedule_exit(args)
        time.sleep(SLOW_FOREVER_S)  # the grandchild owns the port; this leader only waits
        return
    if args.grandchild_pid_file is not None:
        _spawn_grandchild(args.grandchild_pid_file, serve_port=None)
    _schedule_exit(args)
    started = time.monotonic()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), _make_handler(args, started))
    server.daemon_threads = True
    server.serve_forever()


if __name__ == "__main__":
    main()
