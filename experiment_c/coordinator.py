"""Asynchronous coordinator using one uniform aggregation rule."""

from __future__ import annotations

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import torch

from experiment_b.runtime.model import (
    DigitClassifier, clone_state, fedavg, state_checksum, state_from_json, state_to_json,
)


def coordinator_process(
    output_file: str,
    ready_queue: Any | None,
    aggregation_size: int = 2,
    host: str = "127.0.0.1",
    port: int = 0,
    expected_updates: int | None = None,
) -> None:
    """Aggregate each arrival batch; no client-specific scheduling is allowed."""
    torch.manual_seed(7)
    state = clone_state(DigitClassifier().state_dict())
    version = 1
    pending: list[dict[str, Any]] = []
    received_count = 0
    events: list[dict[str, Any]] = []
    lock = threading.RLock()

    def emit(event_type: str, **payload: Any) -> None:
        events.append({
            "event_type": event_type,
            "process_id": os.getpid(),
            "wall_time_ns": time.time_ns(),
            "monotonic_ns": time.perf_counter_ns(),
            **payload,
        })

    emit(
        "global_model_generated", version=version,
        model_checksum=state_checksum(state), contributors=[],
    )

    class Handler(BaseHTTPRequestHandler):
        def _read(self) -> dict[str, Any]:
            size = int(self.headers.get("Content-Length", "0"))
            return json.loads(self.rfile.read(size) or b"{}")

        def _send(self, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            with lock:
                if self.path == "/model":
                    self._send({"version": version, "state": state_to_json(state)})
                elif self.path == "/status":
                    self._send({"version": version, "pending": len(pending)})
                else:
                    self._send({"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            nonlocal state, version, received_count
            payload = self._read()
            with lock:
                if self.path == "/updates":
                    received_version = version
                    item = {
                        **{key: payload[key] for key in (
                            "client_id", "update_id", "base_version", "training_end_version"
                        )},
                        "received_version": received_version,
                        "state": state_from_json(payload["state"]),
                    }
                    pending.append(item)
                    received_count += 1
                    emit("update_received", **{k: v for k, v in item.items() if k != "state"})
                    incorporated_in = None
                    if len(pending) >= aggregation_size:
                        batch = pending[:aggregation_size]
                        del pending[:aggregation_size]
                        state = fedavg([state] + [entry["state"] for entry in batch])
                        version += 1
                        incorporated_in = version
                        update_ids = [entry["update_id"] for entry in batch]
                        emit(
                            "aggregation_completed", version=version,
                            update_ids=update_ids,
                            contributors=[entry["client_id"] for entry in batch],
                            model_checksum=state_checksum(state),
                        )
                    self._send({
                        "received_version": received_version,
                        "incorporated_in": incorporated_in,
                    })
                    if expected_updates is not None and received_count >= expected_updates:
                        threading.Thread(target=server.shutdown, daemon=True).start()
                elif self.path == "/shutdown":
                    self._send({"shutdown": True})
                    threading.Thread(target=server.shutdown, daemon=True).start()
                else:
                    self._send({"error": "not found"})

        def log_message(self, _format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer((host, port), Handler)
    bound_host, bound_port = server.server_address
    if ready_queue is not None:
        ready_queue.put({"url": f"http://{bound_host}:{bound_port}", "pid": os.getpid()})
    server.serve_forever()
    server.server_close()
    path = Path(output_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(event, sort_keys=True) + "\n")
