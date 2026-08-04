"""HTTP coordinator process: owns global weights, never client data."""

from __future__ import annotations

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import torch

from experiment_b.runtime.ledger import HashChainedLedger
from experiment_b.runtime.model import (
    DigitClassifier, clone_state, fedavg, state_checksum, state_from_json, state_to_json,
)


def coordinator_process(
    scenario_id: str, output_dir: str, ready_queue: Any
) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(7)
    state = clone_state(DigitClassifier().state_dict())
    version = 1
    pending: dict[str, dict[str, torch.Tensor]] = {}
    submitted: set[str] = set()
    events: list[dict[str, Any]] = []
    ledger = HashChainedLedger(scenario_id)
    lock = threading.RLock()

    def current_model() -> str:
        return f"GM{version}"

    def emit(event_type: str, *, on_chain: bool = False, **payload: Any) -> dict[str, Any]:
        event = {
            "event_type": event_type,
            "scenario_id": scenario_id,
            "process_role": "coordinator",
            "process_id": os.getpid(),
            "wall_time_ns": time.time_ns(),
            "monotonic_ns": time.perf_counter_ns(),
            **payload,
        }
        if on_chain:
            record = ledger.record(event_type, event)
            event.update(
                transaction_id=record.transaction_id,
                block_id=record.block_id,
                block_hash=record.block_hash,
            )
        events.append(event)
        return event

    emit(
        "global_model_generated", model_id="GM1", version=1, derived_from=None,
        current_model="GM1", model_checksum=state_checksum(state),
    )

    class Handler(BaseHTTPRequestHandler):
        def _read(self) -> dict[str, Any]:
            size = int(self.headers.get("Content-Length", "0"))
            return json.loads(self.rfile.read(size) or b"{}")

        def _send(self, payload: dict[str, Any], status: int = 200) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            with lock:
                if self.path == "/model":
                    self._send(
                        {"model_id": current_model(), "version": version, "state": state_to_json(state)}
                    )
                elif self.path == "/status":
                    self._send(
                        {
                            "model_id": current_model(), "version": version,
                            "pid": os.getpid(), "submitted": sorted(submitted),
                            "pending": sorted(pending),
                        }
                    )
                else:
                    self._send({"error": "not found"}, 404)

        def do_POST(self) -> None:  # noqa: N802
            nonlocal state, version
            payload = self._read()
            with lock:
                if self.path == "/submission":
                    submitted.add(payload["update_id"])
                    event = emit(
                        "update_submitted", on_chain=True,
                        update_id=payload["update_id"], client_id=payload["client_id"],
                        base_model=payload["base_model"], current_model=current_model(),
                    )
                    self._send(event)
                    return
                if self.path == "/updates":
                    update_id = payload["update_id"]
                    client_id = payload["client_id"]
                    update_state = state_from_json(payload["state"])
                    emit(
                        "update_received", on_chain=update_id == "U1", update_id=update_id,
                        client_id=client_id, base_model=payload["base_model"],
                        current_model=current_model(),
                    )
                    pending[update_id] = update_state
                    emit(
                        "update_accepted", on_chain=update_id == "U1", update_id=update_id,
                        client_id=client_id, current_model=current_model(),
                        acceptance_result="accepted",
                    )
                    self._send({"accepted": True, "current_model": current_model()})
                    return
                if self.path == "/aggregate-background":
                    update_ids = payload["update_ids"]
                    base_id = current_model()
                    state = fedavg([pending.pop(update_id) for update_id in update_ids])
                    version = int(payload["target_version"])
                    emit(
                        "background_aggregation_completed", aggregation_id=f"A{version}",
                        input_model=base_id, output_model=current_model(), current_model=base_id,
                        contributors=payload["clients"],
                    )
                    emit(
                        "global_model_generated", model_id=current_model(), version=version,
                        derived_from=base_id, current_model=current_model(),
                        model_checksum=state_checksum(state),
                    )
                    self._send({"model_id": current_model(), "version": version})
                    return
                if self.path == "/incorporate-u1":
                    base_id = current_model()
                    emit(
                        "update_incorporated", on_chain=True, update_id="U1",
                        aggregation_id="A4", current_model=base_id,
                    )
                    state = fedavg([state, pending.pop("U1")])
                    version = 4
                    emit(
                        "aggregation_completed", on_chain=True, aggregation_id="A4",
                        update_id="U1", input_model=base_id, output_model="GM4",
                        current_model=base_id,
                    )
                    emit(
                        "global_model_generated", model_id="GM4", version=4,
                        derived_from=base_id, current_model="GM4",
                        model_checksum=state_checksum(state),
                    )
                    self._send({"model_id": "GM4", "version": 4})
                    return
                if self.path == "/shutdown":
                    self._send({"shutdown": True})
                    threading.Thread(target=server.shutdown, daemon=True).start()
                    return
                self._send({"error": "not found"}, 404)

        def log_message(self, _format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    host, port = server.server_address
    ready_queue.put({"url": f"http://{host}:{port}", "pid": os.getpid()})
    server.serve_forever()
    server.server_close()
    with (output / "coordinator_log.jsonl").open("w", encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(event, sort_keys=True) + "\n")
    (output / "ledger.json").write_text(
        json.dumps(ledger.to_dicts(), indent=2, sort_keys=True), encoding="utf-8"
    )
    (output / "ledger_verified.txt").write_text(str(ledger.verify()), encoding="utf-8")
