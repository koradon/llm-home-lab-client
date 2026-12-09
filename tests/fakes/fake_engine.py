"""Process fake for engine children. Stands in for llama-server and splash in tests.

It is a stdlib HTTP server with the endpoint shapes the node reads. It never loads a model.
Slot state is in memory: lab chats mark the slot named by ``id_slot`` while they work, and
``POST /control/processing`` lets a test put a foreign request on chosen slots.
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
CHAT_PATH = "/v1/chat/completions"


class SlotState:
    """Slots that are processing: lab chats (``lab``) and test-controlled foreign work.

    Each new occupant of a slot gets a fresh ``id_task``, as llama-server does; an idle slot
    reports -1.
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.lab: set[int] = set()
        self.foreign: set[int] = set()
        self.task_ids: dict[int, int] = {}
        self._next_task = 0

    def _occupy(self, slot: int) -> None:
        self._next_task += 1
        self.task_ids[slot] = self._next_task

    def start_lab(self, slot: int) -> None:
        with self.lock:
            self.lab.add(slot)
            self._occupy(slot)

    def end_lab(self, slot: int) -> None:
        with self.lock:
            self.lab.discard(slot)
            self.task_ids.pop(slot, None)

    def set_foreign(self, slots: set[int]) -> None:
        with self.lock:
            for slot in self.foreign - slots:
                self.task_ids.pop(slot, None)
            for slot in slots - self.foreign:
                self._occupy(slot)
            self.foreign = set(slots)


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
    parser.add_argument("--chat-queue", type=float, default=0.0)
    parser.add_argument("--chat-work", type=float, default=0.0)
    parser.add_argument("--chat-body-delay", type=float, default=0.0)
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


def _make_handler(
    args: argparse.Namespace, started: float, slots: SlotState
) -> type[BaseHTTPRequestHandler]:
    never_ready = args.slow_model is not None and args.model == args.slow_model

    def is_ready() -> bool:
        if never_ready:
            return False
        return bool(time.monotonic() - started >= args.ready_after)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *params: Any) -> None:
            return

        def _send(self, code: int, body: Any) -> None:
            data = json.dumps(body).encode()
            self._headers(code, len(data))
            self.wfile.write(data)

        def _headers(self, code: int, length: int) -> None:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(length))
            self.end_headers()
            self.wfile.flush()

        def _echo(self) -> dict[str, Any]:
            return {
                "host": self.headers.get("Host"),
                "path": self.path,
                "authorization": self.headers.get("Authorization"),
                "content_encoding": self.headers.get("Content-Encoding"),
            }

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == args.ready_path:
                ready = is_ready()
                self._send(200 if ready else 503, {"status": "ok" if ready else "loading"})
            elif path == "/status":
                self._send(200, {"model": args.status_model})
            elif path == "/slots":
                with slots.lock:
                    processing = slots.lab | slots.foreign | set(range(args.busy))
                    tasks = dict(slots.task_ids)
                listing = [
                    {"id": i, "is_processing": i in processing, "id_task": tasks.get(i, -1)}
                    for i in range(args.slots)
                ]
                self._send(200, listing)
            elif path == "/props":
                self._send(200, {**self._echo(), "total_slots": args.slots})
            else:
                self._send(404, {"error": {"code": "not_found", "message": path}})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode(errors="replace")
            path = self.path.split("?", 1)[0]
            if path == "/control/processing":
                chosen = set(json.loads(raw).get("slots", []))
                slots.set_foreign(chosen)
                self._send(200, {"foreign": sorted(chosen)})
            elif path == CHAT_PATH:
                self._chat(raw)
            else:
                self._send(200, {**self._echo(), "body": raw})

        def _chat(self, raw: str) -> None:
            try:
                body = json.loads(raw)
            except ValueError:
                body = {}
            slot = body.get("id_slot", 0) if isinstance(body, dict) else 0
            time.sleep(args.chat_queue)
            slots.start_lab(slot)
            time.sleep(args.chat_work)
            slots.end_lab(slot)
            data = json.dumps({**self._echo(), "body": raw, "slot": slot}).encode()
            self._headers(200, len(data))
            time.sleep(args.chat_body_delay)
            self.wfile.write(data)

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
    handler = _make_handler(args, started, SlotState())
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    server.daemon_threads = True
    server.serve_forever()


if __name__ == "__main__":
    main()
