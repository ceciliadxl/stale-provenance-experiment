"""Run real PyTorch FL work while injecting delays at runtime boundaries."""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import torch

from .events import RuntimeEventBus
from .ledger import HashChainedLedger
from .model import (
    DigitClassifier,
    clone_state,
    fedavg,
    make_client_loaders,
    state_from_json,
    state_checksum,
    state_to_json,
    train_local,
)


SCENARIOS = ("training_delay", "network_delay", "queue_delay")


@dataclass
class ScenarioRun:
    scenario_id: str
    bus: RuntimeEventBus
    ledger: HashChainedLedger
    model_checksums: dict[str, float]
    duration_seconds: float


class Coordinator:
    def __init__(self, scenario_id: str, bus: RuntimeEventBus, loaders: dict) -> None:
        torch.manual_seed(7)
        self.scenario_id = scenario_id
        self.bus = bus
        self.loaders = loaders
        self.state = clone_state(DigitClassifier().state_dict())
        self.version = 1
        self.pending: dict[str, dict[str, torch.Tensor]] = {}
        self._lock = threading.RLock()
        self.bus.emit(
            "global_model_generated", model_id="GM1", version=1,
            derived_from=None, current_model="GM1", model_checksum=state_checksum(self.state),
        )

    @property
    def current_model(self) -> str:
        return f"GM{self.version}"

    def snapshot(self) -> tuple[str, dict[str, torch.Tensor]]:
        with self._lock:
            return self.current_model, clone_state(self.state)

    def receive(self, update_id: str, state: dict[str, torch.Tensor]) -> None:
        with self._lock:
            self.bus.emit(
                "update_received", on_chain=True, update_id=update_id,
                client_id="HospitalA", current_model=self.current_model,
            )
            self.pending[update_id] = clone_state(state)
            self.bus.emit(
                "update_accepted", on_chain=True, update_id=update_id,
                client_id="HospitalA", current_model=self.current_model,
                acceptance_result="accepted",
            )

    def advance_with_fast_clients(self) -> None:
        """Perform real B/C local training and create the next global model."""
        with self._lock:
            base_id = self.current_model
            base = clone_state(self.state)
        updates = [
            train_local(base, self.loaders[client])[0]
            for client in ("HospitalB", "HospitalC")
        ]
        with self._lock:
            next_version = self.version + 1
            aggregation_id = f"A{next_version}"
            self.state = fedavg(updates)
            self.version = next_version
            self.bus.emit(
                "background_aggregation_completed",
                aggregation_id=aggregation_id,
                input_model=base_id,
                output_model=self.current_model,
                current_model=base_id,
            )
            self.bus.emit(
                "global_model_generated", model_id=self.current_model,
                version=self.version, derived_from=base_id,
                current_model=self.current_model, model_checksum=state_checksum(self.state),
            )

    def incorporate_u1(self) -> None:
        with self._lock:
            input_model = self.current_model
            update = self.pending["U1"]
            self.bus.emit(
                "update_incorporated", on_chain=True, update_id="U1",
                aggregation_id="A4", current_model=input_model,
            )
            self.state = fedavg([self.state, update])
            self.version = 4
            self.bus.emit(
                "aggregation_completed", on_chain=True, aggregation_id="A4",
                update_id="U1", input_model=input_model, output_model="GM4",
                current_model=input_model,
            )
            self.bus.emit(
                "global_model_generated", model_id="GM4", version=4,
                derived_from=input_model, current_model="GM4",
                model_checksum=state_checksum(self.state),
            )


def _start_http_server(coordinator: Coordinator) -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/updates":
                self.send_error(404)
                return
            size = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(size))
            coordinator.receive(payload["update_id"], state_from_json(payload["state"]))
            response = json.dumps({"accepted": True}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

        def log_message(self, _format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return server, f"http://{host}:{port}/updates"


def _post_update(url: str, state: dict[str, torch.Tensor]) -> None:
    body = json.dumps({"update_id": "U1", "state": state_to_json(state)}).encode()
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        if response.status != 200:
            raise RuntimeError(f"Coordinator returned HTTP {response.status}")


def run_scenario(scenario_id: str, data_root: Path) -> ScenarioRun:
    if scenario_id not in SCENARIOS:
        raise ValueError(f"Unknown runtime scenario: {scenario_id}")
    run_started = time.perf_counter()
    ledger = HashChainedLedger(scenario_id)
    bus = RuntimeEventBus(scenario_id, ledger)
    loaders = make_client_loaders(data_root)
    coordinator = Coordinator(scenario_id, bus, loaders)
    server, endpoint = _start_http_server(coordinator)
    try:
        base_model, base_state = coordinator.snapshot()
        started = threading.Event()
        completed: dict[str, Any] = {}

        def train_hospital_a() -> None:
            bus.emit(
                "training_started", update_id="U1", client_id="HospitalA",
                base_model=base_model, current_model=coordinator.current_model,
            )
            started.set()
            state, loss = train_local(
                base_state,
                loaders["HospitalA"],
                delay_per_batch=0.22 if scenario_id == "training_delay" else 0.0,
            )
            completed["state"] = state
            completed["loss"] = loss
            bus.emit(
                "training_completed", update_id="U1", client_id="HospitalA",
                base_model=base_model, current_model=coordinator.current_model,
                training_loss=loss,
            )

        training_thread = threading.Thread(target=train_hospital_a)
        training_thread.start()
        started.wait(timeout=5)
        if scenario_id == "training_delay":
            coordinator.advance_with_fast_clients()  # GM2
            coordinator.advance_with_fast_clients()  # GM3
        training_thread.join(timeout=30)
        if training_thread.is_alive():
            raise TimeoutError("HospitalA training did not complete")

        bus.emit(
            "update_submitted", on_chain=True, update_id="U1",
            client_id="HospitalA", base_model=base_model,
            current_model=coordinator.current_model,
        )

        if scenario_id == "network_delay":
            gate = threading.Event()
            sender = threading.Thread(
                target=lambda: (gate.wait(), _post_update(endpoint, completed["state"]))
            )
            sender.start()
            coordinator.advance_with_fast_clients()  # GM2
            coordinator.advance_with_fast_clients()  # GM3
            gate.set()
            sender.join(timeout=30)
        else:
            _post_update(endpoint, completed["state"])

        if scenario_id == "queue_delay":
            coordinator.advance_with_fast_clients()  # GM2
            coordinator.advance_with_fast_clients()  # GM3

        coordinator.incorporate_u1()  # GM4
        coordinator.advance_with_fast_clients()  # GM5
        coordinator.advance_with_fast_clients()  # GM6
        if not ledger.verify():
            raise RuntimeError("Hash-chained ledger verification failed")
        checksums = {
            event["model_id"]: float(event["model_checksum"])
            for event in bus.audit_log.events
            if event["event_type"] == "global_model_generated"
        }
        return ScenarioRun(
            scenario_id, bus, ledger, checksums, time.perf_counter() - run_started
        )
    finally:
        server.shutdown()
        server.server_close()
