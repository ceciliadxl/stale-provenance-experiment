"""Small append-only hash-chained ledger used by Experiment B."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class LedgerRecord:
    transaction_id: str
    block_id: str
    event_type: str
    payload_hash: str
    previous_hash: str
    block_hash: str
    timestamp_ns: int


class HashChainedLedger:
    """Seal every runtime lifecycle event into its own deterministic block."""

    def __init__(self, scenario_id: str) -> None:
        self.scenario_id = scenario_id
        self.records: list[LedgerRecord] = []
        self._lock = threading.Lock()

    def record(self, event_type: str, payload: dict[str, Any]) -> LedgerRecord:
        with self._lock:
            index = len(self.records) + 1
            transaction_id = f"RTX_{self.scenario_id}_{index:03d}"
            block_id = f"RBLOCK_{self.scenario_id}_{index:03d}"
            previous_hash = self.records[-1].block_hash if self.records else "GENESIS"
            canonical = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
            payload_hash = hashlib.sha256(canonical).hexdigest()
            block_hash = hashlib.sha256(
                f"{block_id}|{transaction_id}|{payload_hash}|{previous_hash}".encode()
            ).hexdigest()
            record = LedgerRecord(
                transaction_id=transaction_id,
                block_id=block_id,
                event_type=event_type,
                payload_hash=payload_hash,
                previous_hash=previous_hash,
                block_hash=block_hash,
                timestamp_ns=time.time_ns(),
            )
            self.records.append(record)
            return record

    def verify(self) -> bool:
        previous = "GENESIS"
        for record in self.records:
            expected = hashlib.sha256(
                f"{record.block_id}|{record.transaction_id}|{record.payload_hash}|{previous}".encode()
            ).hexdigest()
            if record.previous_hash != previous or record.block_hash != expected:
                return False
            previous = record.block_hash
        return True

    def to_dicts(self) -> list[dict[str, Any]]:
        return [asdict(record) for record in self.records]
