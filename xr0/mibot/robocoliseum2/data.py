"""Independent XR0 source-v2 encoder. Recorded EEF targets are authoritative.

Field and range inputs originate in the audited v2 source inventory.
"""

from __future__ import annotations

from bisect import bisect_right
import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .contract import DIM, HORIZON, PROFILES

CAMERAS = (
    "observation.images.top_head",
    "observation.images.hand_left",
    "observation.images.hand_right",
)
GROUP_PROFILES = {p.norm_group: p for p in PROFILES.values()}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def field(raw, profile, prefix, name):
    specs = profile[
        "source_state_fields" if prefix == "state" else "source_action_fields"
    ]
    spec = specs[f"{prefix}/{name}"]
    indices = spec["indices"]
    if len(indices) != spec["dimensions"] or len(set(indices)) != len(indices):
        raise ValueError(f"Invalid field indices: {prefix}/{name}")
    raw = np.asarray(raw)
    if raw.ndim != 2 or any(
        type(i) is not int or not 0 <= i < raw.shape[1] for i in indices
    ):
        raise ValueError(f"Invalid raw width: {prefix}/{name}")
    result = raw[:, indices]
    if not np.isfinite(result).all():
        raise ValueError(f"Nonfinite source field: {prefix}/{name}")
    return result


def source_masks(profile):
    p = GROUP_PROFILES[profile["norm_group"]]
    if profile["EEF_frame"] != p.frame or bool(profile["body_blocks_enabled"]) != p.wbc:
        raise ValueError("Source frame or body gate disagrees with XR0 profile")
    if (
        profile["source_state_fields"]["state/joint/position"]["dimensions"]
        != p.arm_dof * 2
    ):
        raise ValueError("Source arm width disagrees with XR0 profile")
    for prefix, key in (
        ("state", "source_state_fields"),
        ("action", "source_action_fields"),
    ):
        for side in ("left", "right"):
            spec = profile[key][f"{prefix}/{side}_effector/position"]
            if spec["dimensions"] != p.hand_dof:
                raise ValueError("Source hand width disagrees with XR0 profile")
            if p.hand_dof == 20:
                expected = [
                    f"hand_{side[0]}_{finger}_joint{j}"
                    for finger in ("thumb", "index", "middle", "ring", "pinky")
                    for j in range(1, 5)
                ]
                # Some v2 tasks omit joint names. Preserve all 20 source channels per side
                # without reordering when names are unavailable.
                if "joint_names" in spec and spec["joint_names"] != expected:
                    raise ValueError("Unverified Wuji source joint order")
    return p.masks()


def source_eef(raw, profile, prefix):
    names = profile[f"{prefix}_EEF_fields"]
    if len(names) != 2 or any(not n.startswith(prefix + "/") for n in names):
        raise ValueError("Explicit recorded EEF position/quaternion fields required")
    pos = (
        field(raw, profile, prefix, names[0][len(prefix) + 1 :])
        .astype(np.float64)
        .reshape(-1, 2, 3)
    )
    quat = (
        field(raw, profile, prefix, names[1][len(prefix) + 1 :])
        .astype(np.float64)
        .reshape(-1, 2, 4)
    )
    if np.any(np.abs(np.linalg.norm(quat, axis=-1) - 1) > 0.01):
        raise ValueError("Source XYZW quaternion is not unit length")
    rot = Rotation.from_quat(quat.reshape(-1, 4)).as_matrix().reshape(-1, 2, 3, 3)
    if prefix == "action":
        transform = np.asarray(profile["action_EEF_to_training_frame"], np.float64)
        if (
            transform.shape != (4, 4)
            or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1])
            or not np.allclose(
                transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-7
            )
            or not np.isclose(np.linalg.det(transform[:3, :3]), 1)
        ):
            raise ValueError("Invalid action-to-training rigid transform")
        pos = (transform[:3, :3] @ pos[..., None])[..., 0] + transform[:3, 3]
        rot = transform[:3, :3] @ rot
    return pos, rot


def prepare_episode(states, actions, profile):
    if not len(states) or len(states) != len(actions):
        raise ValueError("Empty or mismatched episode")
    sm, am = source_masks(profile)
    p = GROUP_PROFILES[profile["norm_group"]]
    state = np.zeros((len(states), DIM), np.float32)
    target = np.zeros((len(actions), DIM), np.float32)
    joints = field(states, profile, "state", "joint/position")
    for side_idx, side in enumerate(("left", "right")):
        start = side_idx * 7
        state[:, start : start + p.arm_dof] = joints[
            :, side_idx * p.arm_dof : (side_idx + 1) * p.arm_dof
        ]
        start = 22 + side_idx * 20
        state[:, start : start + p.hand_dof] = field(
            states, profile, "state", f"{side}_effector/position"
        )
        target[:, start : start + p.hand_dof] = field(
            actions, profile, "action", f"{side}_effector/position"
        )
    if p.wbc:
        state[:, 14:19] = field(states, profile, "state", "waist/position")
        target[:, 14:19] = field(actions, profile, "action", "waist/position")
        components = profile["base_action_components"]
        if components != [0, 1, 5]:
            raise ValueError("Unbound base velocity component order")
        target[:, 19:22] = field(actions, profile, "action", "robot/velocity")[
            :, components
        ]
    sp, sr = source_eef(states, profile, "state")
    ap, ar = source_eef(actions, profile, "action")
    return dict(
        state=state,
        target=target,
        sp=sp,
        sr=sr,
        ap=ap,
        ar=ar,
        state_mask=sm,
        action_mask=am,
    )


def action_windows(prepared, starts):
    starts = np.asarray(starts)
    n = len(prepared["state"])
    if (
        starts.ndim != 1
        or starts.dtype.kind not in "iu"
        or np.any(starts < 0)
        or np.any(starts >= n)
    ):
        raise IndexError("Integer starts must be within one episode")
    future = starts[:, None] + np.arange(HORIZON)
    valid = future < n
    future = np.minimum(future, n - 1)
    output = prepared["target"][future].copy()
    for side in range(2):
        anchor_inverse = prepared["sr"][starts, side].transpose(0, 2, 1)
        dp = prepared["ap"][future, side] - prepared["sp"][starts, side, None]
        output[:, :, side * 7 : side * 7 + 3] = (
            anchor_inverse[:, None] @ dp[..., None]
        )[..., 0]
        dr = anchor_inverse[:, None] @ prepared["ar"][future, side]
        output[:, :, side * 7 + 3 : side * 7 + 6] = (
            Rotation.from_matrix(dr.reshape(-1, 3, 3))
            .as_rotvec()
            .reshape(-1, HORIZON, 3)
        )
    if prepared["action_mask"][14]:
        output[:, :, 14:19] -= prepared["state"][starts, None, 14:19]
    mask = valid[:, :, None] & prepared["action_mask"][None, None, :]
    if not np.isfinite(output).all():
        raise ValueError("Nonfinite encoded action")
    return output, mask


def recover_eef(action, prepared, start):
    """Inverse for conversion verification; runtime geometry is bound separately."""
    action = np.asarray(action)
    result = {}
    for i, side in enumerate(("left", "right")):
        result[side + "_position"] = (
            prepared["sp"][start, i]
            + action[:, i * 7 : i * 7 + 3] @ prepared["sr"][start, i].T
        )
        result[side + "_rotation"] = (
            prepared["sr"][start, i]
            @ Rotation.from_rotvec(action[:, i * 7 + 3 : i * 7 + 6]).as_matrix()
        )
    return result


class RangeIndex:
    """Compact ordered inclusive ranges; never allocate one record per frame."""

    def __init__(self, episodes):
        self.ends, self.ranges = [], []
        for ei, episode in enumerate(episodes):
            last = -1
            for lo, hi in episode["sample_ranges"]:
                if (
                    type(lo) is not int
                    or type(hi) is not int
                    or not last < lo <= hi < episode["length"]
                ):
                    raise ValueError(
                        "Overlapping, unordered or out-of-episode sampling range"
                    )
                last = hi
                self.ends.append((self.ends[-1] if self.ends else 0) + hi - lo + 1)
                self.ranges.append((ei, lo))

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def locate(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        r = bisect_right(self.ends, index)
        ei, lo = self.ranges[r]
        return ei, lo + index - (self.ends[r - 1] if r else 0)


def load_episode(root, episode, profile):
    import pyarrow.parquet as pq

    path = Path(root) / episode["task"] / episode["file"]
    if sha256(path) != episode["file_sha256"]:
        raise ValueError("Source parquet SHA changed")
    table = pq.read_table(
        path,
        columns=[
            "observation.state",
            "action",
            "episode_index",
            "frame_index",
            "index",
        ],
    )
    rows = np.flatnonzero(
        np.asarray(table["episode_index"]) == episode["episode_index"]
    )
    if (
        len(rows) != episode["length"]
        or not len(rows)
        or not np.array_equal(rows, np.arange(rows[0], rows[0] + len(rows)))
    ):
        raise ValueError("Episode length or row continuity mismatch")
    for name, start in (("frame_index", 0), ("index", episode["dataset_from_index"])):
        if not np.array_equal(
            np.asarray(table[name])[rows], np.arange(start, start + len(rows))
        ):
            raise ValueError(f"Source {name} mismatch")
    arrays = []
    for name in ("observation.state", "action"):
        column = table[name].combine_chunks()
        lengths = np.asarray(column.value_lengths())
        if np.any(lengths != lengths[0]):
            raise ValueError("Varying parquet row width")
        arrays.append(np.asarray(column.flatten()).reshape(-1, int(lengths[0]))[rows])
    return prepare_episode(*arrays, profile)


class ActionMoments:
    """Per-horizon, per-channel float64 parallel Welford population moments."""

    def __init__(self):
        self.count = np.zeros((HORIZON, DIM), np.int64)
        self.mean = np.zeros((HORIZON, DIM), np.float64)
        self.m2 = self.mean.copy()

    def merge(self, count, mean, m2):
        combined = self.count + count
        delta = mean - self.mean
        denominator = np.maximum(combined, 1)
        self.mean += delta * count / denominator
        self.m2 += m2 + delta * delta * self.count * count / denominator
        self.count = combined

    def add(self, action, mask):
        action = np.asarray(action, np.float64)
        mask = np.asarray(mask, bool)
        if (
            action.shape != mask.shape
            or action.shape[1:] != (HORIZON, DIM)
            or not np.isfinite(action).all()
        ):
            raise ValueError("Invalid moments input")
        count = mask.sum(0)
        mean = np.where(mask, action, 0).sum(0) / np.maximum(count, 1)
        m2 = np.where(mask, (action - mean) ** 2, 0).sum(0)
        self.merge(count, mean, m2)

    def values(self):
        return self.mean.copy(), np.sqrt(
            np.maximum(self.m2, 0) / np.maximum(self.count, 1)
        )
