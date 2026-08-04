"""Independent runtime event sinks for audit truth and provenance capture."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

from .ledger import HashChainedLedger


class EventSink:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def append(self, event: dict[str, Any]) -> None:
        with self._lock:
            self.events.append(dict(event))

    def write_jsonl(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for event in self.events:
                handle.write(json.dumps(event, sort_keys=True) + "\n")
        return path


class RuntimeEventBus:
    """Fan runtime facts into two separate stores plus optional ledger evidence."""

    def __init__(self, scenario_id: str, ledger: HashChainedLedger) -> None:
        self.scenario_id = scenario_id
        self.ledger = ledger
        self.audit_log = EventSink()
        self.provenance = EventSink()
        self._sequence = 0
        self._lock = threading.Lock()

    def emit(self, event_type: str, *, on_chain: bool = False, **payload: Any) -> dict[str, Any]:
        with self._lock:
            self._sequence += 1
            event = {
                "sequence": self._sequence,
                "scenario_id": self.scenario_id,
                "event_type": event_type,
                "wall_time_ns": time.time_ns(),
                "monotonic_ns": time.perf_counter_ns(),
                **payload,
            }
            if on_chain:
                record = self.ledger.record(event_type, event)
                event["transaction_id"] = record.transaction_id
                event["block_id"] = record.block_id
                event["block_hash"] = record.block_hash
            self.audit_log.append(event)
            self.provenance.append(event)
            return event
