"""XR0 raw EEF64 state/action boundary and single-anchor bounded IK.

The shipped geometry is a candidate. It is intentionally refused for deployment
until a current worker/source/assets binding and XR0 qualification are supplied.
"""

from dataclasses import dataclass
import copy
import json
import logging
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .contract import PROFILES, compose_state, denormalize_action
from .data import sha256
from .protocol import IDENTITIES, canonical_identity
from .kinematics.sdk import SDKArmIK, POLICY_VERSION, BACKEND
from .kinematics.urdf import transform

LOG = logging.getLogger("xr0.robocoliseum2")


def integrate_body_velocity(velocity, dt):
    velocity = np.asarray(velocity, np.float64)
    if (
        velocity.ndim != 2
        or velocity.shape[1] != 3
        or not len(velocity)
        or not np.isfinite(velocity).all()
    ):
        raise ValueError("Finite K,3 body velocity required")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Positive control dt required")
    out = np.zeros_like(velocity)
    x = y = yaw = 0.0
    for i, (vx, vy, wz) in enumerate(velocity):
        angle = wz * dt
        a = dt * np.sinc(angle / np.pi)
        b = dt * angle / 2 * np.sinc(angle / (2 * np.pi)) ** 2
        dx, dy = a * vx - b * vy, b * vx + a * vy
        x += np.cos(yaw) * dx - np.sin(yaw) * dy
        y += np.sin(yaw) * dx + np.cos(yaw) * dy
        yaw += angle
        out[i] = x, y, yaw
    if not np.isfinite(out).all():
        raise ValueError("Body integration overflow")
    return out


@dataclass
class ControlObservation:
    state: np.ndarray
    seeds: dict
    anchors: dict
    hands_wire: np.ndarray
    waist: np.ndarray | None
    diagnostics: dict


class XR0Codec:
    def __init__(
        self,
        profile,
        binding_path,
        *,
        stats_path=None,
        stats_sha256=None,
        allow_unqualified_for_replay=False,
        qualification_profile=None,
    ):
        self.binding = json.loads(Path(binding_path).read_text())
        if self.binding["schema"] != "xr0_runtime_geometry_candidate_v1":
            raise ValueError("XR0 geometry binding schema required")
        if qualification_profile is not None and qualification_profile != profile:
            raise ValueError(
                "Physical qualification is limited to the declared profile"
            )
        if not self.binding["qualified"] and not (
            allow_unqualified_for_replay or qualification_profile == profile
        ):
            raise ValueError("Candidate geometry is not qualified for XR0 deployment")
        self.profile = profile
        self.p = PROFILES[profile]
        self.control = self.binding["groups"][profile]
        self.names = self.control["joint_names"]
        self.spec = self.binding["models"][self.control["robot_model"]]
        self.dt = self.binding["dt"]
        self.sm, self.am = self.p.masks()
        if (
            self.control["norm_group"] != self.p.norm_group
            or self.control["training_frame"] != self.p.frame
            or self.control["body_enabled"] != self.p.wbc
            or self.dt != 1 / 30
            or self.binding["state_normalization"] != "none"
        ):
            raise ValueError("XR0 control/frame/state contract mismatch")
        if (
            len(self.names["left_arm_joints"]) != self.p.arm_dof
            or len(self.names["right_arm_joints"]) != self.p.arm_dof
            or len(self.names["gripper_joints"]) != 2 * self.p.hand_dof
        ):
            raise ValueError("Control joint widths mismatch")
        if self.p.hand_dof == 20:
            expected = [
                f"hand_{side}_{finger}_joint{joint}"
                for side in ("l", "r")
                for finger in ("thumb", "index", "middle", "ring", "pinky")
                for joint in range(1, 5)
            ]
            if self.names["gripper_joints"] != expected:
                raise ValueError("Wuji wire joint order mismatch")
        for scale in (
            self.control["native_to_wire"],
            self.control["effector_source_per_wire"],
        ):
            if not np.isfinite(scale) or scale == 0:
                raise ValueError("Nonzero finite effector unit scales required")
        self.arms = {}
        for side in ("left", "right"):
            spec = copy.deepcopy(self.spec["arms"][side])
            moving = [joint for joint in spec["joints"] if joint["type"] != "fixed"]
            if len(moving) != self.p.arm_dof:
                raise ValueError("Bound geometry arm width mismatch")
            for joint, name in zip(
                moving, self.names[side + "_arm_joints"], strict=True
            ):
                low, high = self.control["runtime_limits"][name]
                joint["lower"], joint["upper"] = max(low, joint["lower"]), min(
                    high, joint["upper"]
                )
                if joint["lower"] >= joint["upper"]:
                    raise ValueError("Empty worker/geometry limit intersection")
            self.arms[side] = SDKArmIK(
                spec, max_joint_step=0.02 if self.p.norm_group == "g1op" else 0.35
            )
        self.stats = None
        if stats_path is not None:
            if stats_sha256 is None or sha256(stats_path) != stats_sha256:
                raise ValueError("Explicit XR0 statistics SHA binding required")
            stats = json.loads(Path(stats_path).read_text())
            if (
                stats["schema"] != "xr0_source_v2_action_stats_v1"
                or stats["state_normalization"] != "none"
                or stats["epsilon"] != 1e-6
            ):
                raise ValueError("XR0 raw-state statistics required")
            self.stats = stats["groups"][self.p.norm_group]
            if not np.array_equal(
                self.stats["state_mask"], self.sm
            ) or not np.array_equal(self.stats["action_mask"], self.am):
                raise ValueError("XR0 statistics/profile masks mismatch")

    def _clip(self, value, low, high, channel, names, diagnostics):
        value = np.asarray(value, np.float64)
        bounded = np.clip(value, low, high)
        for i in np.flatnonzero(value != bounded):
            item = dict(
                channel=channel,
                joint=names[i],
                raw=float(value[i]),
                bounded=float(bounded[i]),
                delta=float(bounded[i] - value[i]),
            )
            diagnostics["joint_limit_clips"].append(item)
            LOG.warning("joint_limit_clip %s", item)
        return bounded

    def observation(self, params, *, compute_anchors=True):
        if canonical_identity(params) != IDENTITIES[self.profile]:
            raise ValueError("Official identity conflicts with pinned geometry")
        # The worker may provide an asset assertion. It is optional and does not
        # attest server-pinned assets.
        if "runtime_contract" in params:
            runtime = params["runtime_contract"]
            allowed = self.control.get(
                "qualified_robot_usd_sha256", [self.control["robot_usd_sha256"]]
            )
            if (
                not isinstance(runtime, dict)
                or runtime.get("schema_version") != "corobot_runtime_state_v1"
                or runtime.get("robot_usd") != self.control["robot_usd"]
                or runtime.get("robot_usd_sha256") not in allowed
                or runtime.get("robot_cfg") != self.control["policy_robot_cfg"]
                or runtime.get("joint_names") != self.names
            ):
                raise ValueError(
                    "Optional runtime_contract asset/schema/joint order mismatch"
                )
        raw = params["states"]

        def vector(key, width):
            value = np.asarray(raw[key], np.float64)
            if value.shape != (width,) or not np.isfinite(value).all():
                raise ValueError(f"Invalid finite {key} width")
            return value

        q = vector("arm_joint_states", 2 * self.p.arm_dof)
        hands = vector("gripper_states", 2 * self.p.hand_dof)
        diag = dict(
            joint_limit_clips=[],
            anchor_source="clipped_measured_joint_FK_with_bound_TCP",
            geometry_qualified=self.binding["qualified"],
            state_normalization="none",
        )
        if "head_joint_states" in raw:
            names = self.names["head_joints"]
            head = vector("head_joint_states", len(names))
            if names:
                limits = np.asarray(
                    [self.control["runtime_limits"][name] for name in names]
                )
                head = self._clip(
                    head, limits[:, 0], limits[:, 1], "head_observation", names, diag
                )
            # Head is diagnostic telemetry, never an added model feature.
            diag["bounded_head_observation"] = head.tolist()
        seeds, anchors = {}, {}
        for i, side in enumerate(("left", "right")):
            arm = self.arms[side]
            seeds[side] = self._clip(
                q[i * self.p.arm_dof : (i + 1) * self.p.arm_dof],
                arm.lower,
                arm.upper,
                side + "_arm_observation",
                self.names[side + "_arm_joints"],
                diag,
            )
            spec = self.spec["arms"][side]
            anchors[side] = (
                None
                if not compute_anchors
                else (
                    np.linalg.inv(transform(spec["root_T_dataset_base"]))
                    @ arm.fk(seeds[side])
                    @ transform(spec["tip_T_dataset_frame"])
                )
            )
        scale = self.control["native_to_wire"]
        limits = np.asarray(
            [
                self.control["runtime_limits"][name]
                for name in self.names["gripper_joints"]
            ]
        )
        native = self._clip(
            hands / scale,
            limits[:, 0],
            limits[:, 1],
            "effector_observation",
            self.names["gripper_joints"],
            diag,
        )
        wire = native * scale
        source = wire * self.control["effector_source_per_wire"]
        waist = None
        if self.p.wbc:
            limits = np.asarray(
                [
                    self.control["runtime_limits"][name]
                    for name in self.names["waist_joints"]
                ]
            )
            waist = self._clip(
                vector("waist_joint_states", 5),
                limits[:, 0],
                limits[:, 1],
                "waist_observation",
                self.names["waist_joints"],
                diag,
            )
        state = compose_state(
            self.profile,
            left_arm=seeds["left"],
            right_arm=seeds["right"],
            left_hand=source[: self.p.hand_dof],
            right_hand=source[self.p.hand_dof :],
            waist=waist,
        )
        return ControlObservation(state, seeds, anchors, wire, waist, diag)

    def denormalize(self, action):
        if self.stats is None:
            raise ValueError("Bound XR0 statistics required for model output")
        return denormalize_action(
            action, self.stats["mean"], self.stats["std"], self.am
        )

    def result(self, physical_action, observation, *, execute_steps=30):
        action = np.asarray(physical_action, np.float64)
        if (
            action.ndim != 2
            or action.shape[1] != 64
            or not 1 <= len(action) <= 30
            or not np.isfinite(action).all()
            or type(execute_steps) is not int
            or not 1 <= execute_steps <= len(action)
            or np.any(action[:, ~self.am] != 0)
        ):
            raise ValueError(
                "Finite physical K,64 action and valid execution prefix required"
            )
        action = action[:execute_steps]
        result = dict(history={"interval": 0, "last_n": 0}, need_depth=False)
        diag = copy.deepcopy(observation.diagnostics)
        diag.update(
            ik_policy=POLICY_VERSION,
            ik_backend=BACKEND,
            executed_steps=execute_steps,
            ik=[],
        )
        before = {s: (a.sdk_calls, a.rejected_candidates) for s, a in self.arms.items()}
        for i, side in enumerate(("left", "right")):
            anchor = observation.anchors[side]
            seed = observation.seeds[side].copy()
            arm, spec = self.arms[side], self.spec["arms"][side]
            arm.diagnostics.clear()
            joints = []
            for row in action:
                target = np.eye(4)
                target[:3, 3] = anchor[:3, 3] + anchor[:3, :3] @ row[i * 7 : i * 7 + 3]
                target[:3, :3] = (
                    anchor[:3, :3]
                    @ Rotation.from_rotvec(row[i * 7 + 3 : i * 7 + 6]).as_matrix()
                )
                target = (
                    transform(spec["root_T_dataset_base"])
                    @ target
                    @ np.linalg.inv(transform(spec["tip_T_dataset_frame"]))
                )
                seed = arm.solve(target, seed, dt=self.dt).joints
                joints.append(seed.tolist())
            result[side + "_arm"] = dict(
                kind="JOINT_ABS",
                values=joints,
                joint_names=self.names[side + "_arm_joints"],
            )
            diag["ik"].extend(
                dict(side=side, row=j, **record) for j, record in enumerate(arm.diagnostics)
            )
            names = self.names["gripper_joints"][
                i * self.p.hand_dof : (i + 1) * self.p.hand_dof
            ]
            scale = self.control["native_to_wire"]
            native = (
                action[:, 22 + i * 20 : 22 + i * 20 + self.p.hand_dof]
                / self.control["effector_source_per_wire"]
                / scale
            )
            limits = np.asarray(
                [self.control["runtime_limits"][name] for name in names]
            )
            clipped = np.stack(
                [
                    self._clip(
                        row,
                        limits[:, 0],
                        limits[:, 1],
                        side + "_effector_action",
                        names,
                        diag,
                    )
                    for row in native
                ]
            )
            result[side + "_effector"] = (clipped * scale).tolist()
        if self.p.wbc:
            names = self.names["waist_joints"]
            limits = np.asarray(
                [self.control["runtime_limits"][name] for name in names]
            )
            waist = np.stack(
                [
                    self._clip(
                        row + observation.waist,
                        limits[:, 0],
                        limits[:, 1],
                        "waist_action",
                        names,
                        diag,
                    )
                    for row in action[:, 14:19]
                ]
            )
            result["waist"] = dict(
                kind="JOINT_ABS", values=waist.tolist(), joint_names=names
            )
            result["wheels"] = dict(
                kind="POSE_DELTA",
                values=integrate_body_velocity(action[:, 19:22], self.dt).tolist(),
            )
        diag.update(
            native_solve_calls=sum(
                a.sdk_calls - before[s][0] for s, a in self.arms.items()
            ),
            discarded_outside_local_bounds=sum(
                a.rejected_candidates - before[s][1] for s, a in self.arms.items()
            ),
            evaluations_unit="native_solve_calls_not_optimizer_iterations",
            solver_identity={s: a.backend_identity for s, a in self.arms.items()},
        )
        return result, diag

    def terminal_hold(self, params):
        """Complete measured one-frame hold; caller wraps it with official ACK."""
        if params.get("episode_done") is not True:
            raise ValueError("Terminal payload required")
        observation = self.observation(params, compute_anchors=False)
        result = dict(history={"interval": 0, "last_n": 0}, need_depth=False)
        for i, side in enumerate(("left", "right")):
            result[side + "_arm"] = dict(
                kind="JOINT_ABS",
                values=[observation.seeds[side].tolist()],
                joint_names=self.names[side + "_arm_joints"],
            )
            result[side + "_effector"] = [
                observation.hands_wire[
                    i * self.p.hand_dof : (i + 1) * self.p.hand_dof
                ].tolist()
            ]
        if self.p.wbc:
            result["waist"] = dict(
                kind="JOINT_ABS",
                values=[observation.waist.tolist()],
                joint_names=self.names["waist_joints"],
            )
            result["wheels"] = dict(kind="POSE_DELTA", values=[[0.0, 0.0, 0.0]])
        return result, observation.diagnostics
