"""Stateless exact official task/identity routing; task_name is metadata only."""

from dataclasses import dataclass
import json
from pathlib import Path

from .contract import PROFILES
from .data import sha256
from .protocol import IDENTITIES, canonical_identity

CANONICAL = (
    "g1_op",
    "g2_op",
    "g2_crsb90d_manip",
    "g2_crsb90d_wbc",
    "g2_wuji",
    "arx_sim",
    "aloha_sim",
)


@dataclass(frozen=True)
class Selection:
    profile: str
    norm_group: str
    state_mask: tuple
    action_mask: tuple
    ik_model: str
    output_channels: tuple
    source: str
    task_name: str | None
    routes_sha256: str


class TaskRouter:
    def __init__(self, path, *, expected_sha256=None):
        self.sha = sha256(path)
        if expected_sha256 is not None and self.sha != expected_sha256:
            raise ValueError("Official task routes SHA changed")
        data = json.loads(Path(path).read_text())
        if data["schema"] != "xr0_official_task_routes_v1" or data[
            "evaluation_entries"
        ] not in (45, 50):
            raise ValueError("XR0 fixed-scope route schema required")
        if data["evaluation_entries"] == 50:
            tasks = data.get("tasks", [])
            if len(tasks) != 50 or len({t["alias"] for t in tasks}) != 50:
                raise ValueError("Fifty distinct official task entries required")
        self.routes = data["routes"]
        self.profiles = {}
        for name, entries in self.routes.items():
            for entry in entries:
                p = PROFILES[entry["profile"]]
                robot, ee = IDENTITIES[p.name]
                sm, am = p.masks()
                channels = [
                    "left_arm",
                    "right_arm",
                    "left_effector",
                    "right_effector",
                ] + (["waist", "wheels"] if p.wbc else [])
                # Keep route identity checks compatible with the preserved legacy route table.
                if (
                    entry["task_name"] != name
                    or canonical_identity(entry) != (robot, ee)
                    or entry["norm_group"] != p.norm_group
                    or entry["state_mask"] != sm.tolist()
                    or entry["action_mask"] != am.tolist()
                    or entry["output_channels"] != channels
                ):
                    raise ValueError(
                        "Task route profile/identity/mask/channel mismatch"
                    )
                self.profiles[p.name] = entry
        if set(self.profiles) != set(CANONICAL):
            raise ValueError("All seven canonical control profiles required")

    def select(self, params):
        name = params.get("task_name")
        if name is not None and not isinstance(name, str):
            raise ValueError("Official task_name must be a string")
        identity = canonical_identity(params)
        if name in self.routes:
            entries = [
                e for e in self.routes[name] if canonical_identity(e) == identity
            ]
            source = "official_task_name"
            if len(entries) != 1:
                raise ValueError(
                    "Known official task conflicts with robot/effector identity"
                )
        else:
            candidates = [p for p in CANONICAL if IDENTITIES[p] == identity]
            if len(candidates) != 1:
                raise ValueError(
                    "Unknown/missing task_name with ambiguous or unknown robot identity; add exact official mapping"
                )
            entries = [self.profiles[candidates[0]]]
            source = "unique_robot_effector_identity"
        e = entries[0]
        return Selection(
            e["profile"],
            e["norm_group"],
            tuple(e["state_mask"]),
            tuple(e["action_mask"]),
            e["ik_model"],
            tuple(e["output_channels"]),
            source,
            name,
            self.sha,
        )
