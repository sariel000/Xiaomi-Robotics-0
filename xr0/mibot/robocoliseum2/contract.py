"""Physical raw state and normalized EEF64 action contract."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch

DIM, HORIZON, EPSILON = 64, 30, 1e-6
SCHEMA = "xr0_robocoliseum2_contract_v1"
BLOCKS = {
    "arms": (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12),
    "hands": tuple(range(22, 62)),
    "waist": tuple(range(14, 19)),
    "base": (19, 20, 21),
}


@dataclass(frozen=True)
class Profile:
    name: str
    norm_group: str
    arm_dof: int
    hand_dof: int
    frame: str
    wbc: bool = False

    def masks(self):
        state, action = np.zeros(DIM, dtype=bool), np.zeros(DIM, dtype=bool)
        for start in (0, 7):
            state[start : start + self.arm_dof] = True
            action[start : start + 6] = True
        for start in (22, 42):
            state[start : start + self.hand_dof] = True
            action[start : start + self.hand_dof] = True
        if self.wbc:
            state[14:19] = True
            action[14:22] = True
        return state, action


PROFILES = {
    p.name: p
    for p in (
        Profile("g1_op", "g1op", 7, 1, "arm_base_link"),
        Profile("g2_op", "g2op", 7, 1, "arm_base_link"),
        Profile("g2_crsb90d_manip", "g2_ctek90d_manip", 7, 1, "arm_base_link"),
        Profile("g2_crsb90d_wbc", "g2_ctek90d_wbc", 7, 1, "arm_base_link", True),
        Profile("g2_wuji", "g2_wuji", 7, 20, "arm_base_link"),
        Profile("arx", "arx", 6, 1, "base_link"),
        Profile("arx_sim", "arx", 6, 1, "base_link"),
        Profile("aloha", "agilex", 6, 1, "base_link"),
        Profile("aloha_sim", "agilex", 6, 1, "base_link"),
    )
}


def contract_document():
    return {
        "schema": SCHEMA,
        "state_shape": [1, DIM],
        "action_shape": [HORIZON, DIM],
        "slot_ranges": "zero-based, start-inclusive/end-exclusive",
        "state_slots": {
            "left_arm_joints": [0, 7],
            "right_arm_joints": [7, 14],
            "wbc_waist": [14, 19],
            "left_hand": [22, 42],
            "right_hand": [42, 62],
        },
        "state_always_zero": [19, 20, 21, 62, 63],
        "action_slots": {
            "left_local_xyz_rotvec": [0, 6],
            "right_local_xyz_rotvec": [7, 13],
            "wbc_waist_delta": [14, 19],
            "wbc_body_vx_vy_wz": [19, 22],
            "left_absolute_hand": [22, 42],
            "right_absolute_hand": [42, 62],
        },
        "action_always_zero": [6, 13, 62, 63],
        "units": {
            "arm_xyz": "m",
            "arm_rotvec": "rad",
            "arm_joints": "rad",
            "hands": "audited_source_effector_encoding; runtime native/wire scale must be bound",
            "waist": "bound_source_joint_units",
            "base": ["m/s", "m/s", "rad/s"],
        },
        "model_input_allowlist": [
            "current_three_RGB",
            "official_prompt",
            "arm_joint_states",
            "gripper_states",
            "waist_joint_states_WBC_only",
            "server_profile_identity_text",
        ],
        "excluded_model_inputs": [
            "task_name",
            "episode_idx",
            "chassis_states",
            "end_pose",
            "depth",
            "camera_calibration",
            "future_frames",
            "ground_truth",
        ],
        "state_normalization": "none",
        "action_normalization": "(action - mean) / (std + epsilon)",
        "epsilon": EPSILON,
        "arm": "request_anchor_local_xyz_rotvec_delta",
        "hands": "source_absolute",
        "waist": "request_anchor_joint_delta",
        "base": "body_vx_vy_wz",
        "dt": 1 / 30,
        "history": 0,
        "num_steps": 5,
        "execute_steps": 30,
        "prefix_length": 0,
        "image": {
            "views": ["head", "hand_left", "hand_right"],
            "factor": 32,
            "max_pixels": 90000,
        },
        "profiles": {
            k: {
                **asdict(p),
                "state_mask": p.masks()[0].astype(int).tolist(),
                "action_mask": p.masks()[1].astype(int).tolist(),
            }
            for k, p in PROFILES.items()
        },
        "production_ready": False,
        "unbound": [
            "base_tensor_inventory",
            "source_index_sha256",
            "xr0_stats_sha256",
            "worker_geometry_and_units",
        ],
    }


def finite_vector(value, size, name):
    value = np.asarray(value, dtype=np.float32)
    if value.shape != (size,) or not np.isfinite(value).all():
        raise ValueError(f"{name} requires finite shape {(size,)}, got {value.shape}")
    return value


def compose_state(profile, *, left_arm, right_arm, left_hand, right_hand, waist=None):
    p = PROFILES[profile]
    state = np.zeros((1, DIM), dtype=np.float32)
    for start, value, n, name in (
        (0, left_arm, p.arm_dof, "left_arm"),
        (7, right_arm, p.arm_dof, "right_arm"),
        (22, left_hand, p.hand_dof, "left_hand"),
        (42, right_hand, p.hand_dof, "right_hand"),
    ):
        state[0, start : start + n] = finite_vector(value, n, name)
    if p.wbc:
        state[0, 14:19] = finite_vector(waist, 5, "waist")
    elif waist is not None:
        raise ValueError("manipulation state must not consume waist telemetry")
    return state


def validate_stats(mean, std):
    mean, std = np.asarray(mean, np.float32), np.asarray(std, np.float32)
    if mean.shape != (HORIZON, DIM) or std.shape != mean.shape:
        raise ValueError("XR0 statistics require (30, 64)")
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std < 0):
        raise ValueError("Statistics must be finite with nonnegative std")
    return mean, std


def normalize_action(action, mean, std, mask):
    mean, std = validate_stats(mean, std)
    action = np.asarray(action, np.float32)
    if action.shape[-2:] != mean.shape or not np.isfinite(action).all():
        raise ValueError("Action requires finite (..., 30, 64)")
    return np.where(mask, (action - mean) / (std + EPSILON), 0).astype(np.float32)


def denormalize_action(action, mean, std, mask):
    mean, std = validate_stats(mean, std)
    action = np.asarray(action, np.float32)
    if action.shape[-2:] != mean.shape or not np.isfinite(action).all():
        raise ValueError("Action requires finite (..., 30, 64)")
    return np.where(mask, action * (std + EPSILON) + mean, 0).astype(np.float32)


def inference_batch(
    processor_batch, states, profiles, *, device="cpu", dtype=torch.bfloat16
):
    """Build a fresh batch; physical zero is never normalized as the placeholder."""
    if not profiles:
        raise ValueError("At least one explicit profile required")
    if "input_ids" not in processor_batch or "attention_mask" not in processor_batch:
        raise ValueError("Processor input_ids and attention_mask required")
    batch = {
        k: v.to(device=device, dtype=dtype if v.is_floating_point() else v.dtype)
        for k, v in processor_batch.items()
    }
    states = torch.as_tensor(states, device=device, dtype=dtype)
    n = len(profiles)
    if (
        states.shape != (n, 1, DIM)
        or batch["input_ids"].shape[0] != n
        or not torch.isfinite(states).all()
    ):
        raise ValueError(
            "State/processor/profile batch shape or finite values mismatch"
        )
    sm = torch.tensor(
        np.stack([PROFILES[p].masks()[0] for p in profiles]), device=device
    )
    if torch.any(states.masked_select(~sm[:, None])):
        raise ValueError("Inactive state slots must be zero")
    am = torch.tensor(
        np.stack([PROFILES[p].masks()[1] for p in profiles]), device=device
    )
    batch.update(
        state=states,
        action=torch.zeros((n, HORIZON, DIM), device=device, dtype=dtype),
        action_mask=am[:, None].expand(-1, HORIZON, -1).clone(),
        prefix_length=0,
    )
    validate_model_inputs(batch)
    return batch


def validate_model_inputs(batch, *, state_shape=(1, DIM), action_shape=(HORIZON, DIM)):
    required = ("input_ids", "attention_mask", "state", "action", "action_mask")
    missing = [key for key in required if key not in batch]
    if missing:
        raise ValueError(f"Missing explicit model inputs: {missing}")
    if any(not isinstance(batch[key], torch.Tensor) for key in required):
        raise ValueError("Model inputs must be tensors")
    ids, attention = batch["input_ids"], batch["attention_mask"]
    if (
        ids.ndim != 2
        or ids.dtype not in (torch.int32, torch.int64)
        or attention.shape != ids.shape
    ):
        raise ValueError("Integer B,S input_ids and matching attention_mask required")
    n = ids.shape[0]
    if n < 1:
        raise ValueError("Empty model batch")
    for key, shape in (
        ("state", (n, *state_shape)),
        ("action", (n, *action_shape)),
        ("action_mask", (n, *action_shape)),
    ):
        value = batch[key]
        if tuple(value.shape) != tuple(shape) or not torch.isfinite(value).all():
            raise ValueError(f"{key} requires finite shape {shape}")
        if value.device != ids.device:
            raise ValueError(f"{key} and input_ids must share device")
    if (
        not batch["state"].is_floating_point()
        or not batch["action"].is_floating_point()
    ):
        raise ValueError("state/action require floating point dtype")
    mask = batch["action_mask"]
    if (
        not torch.all((mask == 0) | (mask == 1))
        or not mask.reshape(n, -1).any(dim=1).all()
    ):
        raise ValueError("Action mask must be binary and nonempty per sample")
