"""Binary WebSocket transport; each connection/request owns its routing state."""

import asyncio
import json
from pathlib import Path
import time
import uuid

from websockets.legacy.server import serve

from .protocol import pack, unpack


class WebSocketTransport:
    def __init__(
        self,
        backend,
        *,
        health,
        audit_dir=None,
        concurrency=4,
        require_case_markers=True
    ):
        self.backend, self.health = backend, health
        self.audit_dir = Path(audit_dir) if audit_dir else None
        if self.audit_dir:
            self.audit_dir.mkdir(parents=True, exist_ok=False)
        self.slots = asyncio.Semaphore(concurrency)
        self.active_case = None
        self.audit_phase = None
        self.inflight = 0
        evaluation = self.health.get("fixed_evaluation") or {}
        self.case_ids = set(evaluation.get("case_ids", []))
        self.require_case_markers = require_case_markers

    def audit_marker(self, payload):
        """Worker side-channel only; never forwarded into model observations."""
        action, case = payload[len("XR0_AUDIT_") :].split(":", 1)
        if case not in self.case_ids or self.inflight or not self.audit_dir:
            raise ValueError(
                "Unknown case, no audit sink, or inference still in flight"
            )
        if action == "BEGIN" and self.active_case is None:
            self.active_case, self.audit_phase = case, "probe"
        elif (
            action == "NATIVE"
            and self.active_case == case
            and self.audit_phase == "probe"
        ):
            self.audit_phase = "native"
        elif action == "END" and self.active_case == case:
            self.active_case, self.audit_phase = None, None
        else:
            raise ValueError("Overlapping or out-of-order evaluation case marker")
        return dict(case_id=case, action=action, accepted=True)

    async def handle(self, connection, path=None):
        session = uuid.uuid4().hex
        sequence = 0
        async for payload in connection:
            if isinstance(payload, str):
                if payload.startswith("XR0_AUDIT_"):
                    try:
                        result = self.audit_marker(payload)
                    except ValueError as exc:
                        result = dict(error=str(exc))
                    await connection.send(json.dumps(result))
                    continue
                await connection.send(
                    json.dumps(self.health)
                    if payload == "PING"
                    else pack({"error": "Binary MessagePack infer request required"})
                )
                continue
            async with self.slots:
                sequence += 1
                began = time.monotonic()
                case_id, phase = self.active_case, self.audit_phase
                self.inflight += 1
                try:
                    if self.require_case_markers and self.case_ids and case_id is None:
                        response = pack(
                            dict(
                                error="Evaluation worker must open a bound case before inference"
                            )
                        )
                    else:
                        response = await asyncio.to_thread(
                            self.backend, session, payload
                        )
                finally:
                    self.inflight -= 1
                if self.audit_dir:
                    name = session + "_" + uuid.uuid4().hex
                    (self.audit_dir / (name + "_request.msgpack")).write_bytes(payload)
                    (self.audit_dir / (name + "_response.msgpack")).write_bytes(
                        response
                    )
                    decoded = unpack(response)
                    record = dict(
                        session=session,
                        sequence=sequence,
                        case_id=case_id,
                        phase=phase,
                        seconds=time.monotonic() - began,
                        error=decoded.get("error"),
                        server_timing=decoded.get("server_timing"),
                    )
                    (self.audit_dir / (name + ".json")).write_text(
                        json.dumps(record, indent=2) + "\n"
                    )
            await connection.send(response)

    def serve(self, host="127.0.0.1", port=19301):
        return serve(
            self.handle,
            host,
            port,
            compression=None,
            max_size=64 * 1024 * 1024,
            ping_interval=20,
            ping_timeout=60,
        )
