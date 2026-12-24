# Portions adapted from OpenWAM's runtime_ik.py.
# Copyright 2026 OpenWAM Official Team
# SPDX-License-Identifier: Apache-2.0

"""Bounded joint-step policy and result records for the native IK solver."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .urdf import ArmGeometry, IKError, transform, vector

POLICY_VERSION = "xr0_sdk_bounded_control_v1"


@dataclass(frozen=True)
class BoundedSolution:
    joints: np.ndarray
    position_error_m: float
    rotation_error_rad: float
    max_joint_step: float
    evaluations: int
    status: str = "exact"
    strategy: str = "original"
    progress_fraction: float = 1.0


class BoundedArm(ArmGeometry):
    """Return legal progress/hold with diagnostics when pose accuracy is unmet.

    Invalid transforms/seeds/configuration remain errors. No solved joint is
    clipped after solving; all candidates share the original local bounds.
    """

    def __init__(
        self,
        spec,
        *,
        position_tolerance=0.002,
        rotation_tolerance=0.02,
        warning_position_limit=0.005,
        warning_rotation_limit=0.05,
        max_evaluations=120,
        **options
    ):
        super().__init__(spec, **options)
        if not all(
            np.isfinite(value) and value > 0
            for value in (position_tolerance, rotation_tolerance)
        ):
            raise IKError("IK acceptance tolerances must be positive")
        self.position_tolerance = float(position_tolerance)
        self.rotation_tolerance = float(rotation_tolerance)
        if type(max_evaluations) is not int or max_evaluations < 1:
            raise IKError("Positive native solver attempt budget required")
        self.max_evaluations = max_evaluations
        if not (
            np.isfinite([warning_position_limit, warning_rotation_limit]).all()
            and warning_position_limit >= position_tolerance
            and warning_rotation_limit >= rotation_tolerance
        ):
            raise IKError("warning accuracy limits must cover acceptance tolerances")
        self.warning_position_limit = warning_position_limit
        self.warning_rotation_limit = warning_rotation_limit
        self.diagnostics = []

    def solve(self, target, measured_seed, *, dt=None):
        target = transform(target, "IK target")
        seed = vector(measured_seed, self.dof, "measured seed")
        if np.any(seed < self.lower - 1e-8) or np.any(seed > self.upper + 1e-8):
            raise IKError("measured seed outside URDF limits; no silent clipping")
        step = np.full(self.dof, self.max_joint_step)
        if dt is not None:
            if not np.isfinite(dt) or dt <= 0:
                raise IKError("dt must be positive seconds")
            step = np.minimum(step, self.velocity * dt)
        lower = np.maximum(self.lower, seed - step)
        upper = np.minimum(self.upper, seed + step)
        evaluations = 0

        def errors(q, goal=target):
            actual = self.fk(q)
            pos = float(np.linalg.norm(actual[:3, 3] - goal[:3, 3]))
            rot = float(
                Rotation.from_matrix(goal[:3, :3] @ actual[:3, :3].T).magnitude()
            )
            return pos, rot

        def score(e):
            return (e[0] / self.position_tolerance) ** 2 + (
                e[1] / self.rotation_tolerance
            ) ** 2

        def exact(e):
            return e[0] <= self.position_tolerance and e[1] <= self.rotation_tolerance

        def optimize(goal, initial, weight=0.1, budget=None):
            nonlocal evaluations
            q, count = self._optimize_pose(
                goal,
                initial,
                lower,
                upper,
                weight=weight,
                budget=budget or self.max_evaluations,
            )
            evaluations += count
            if not np.isfinite(q).all():
                return None
            if np.any(q < lower - 1e-8) or np.any(q > upper + 1e-8):
                raise IKError("IK result violates local joint bounds")
            return q.copy()

        def finish(q, status, strategy, fraction=1.0):
            pos, rot = errors(q)
            delta = float(np.max(np.abs(q - seed)))
            solution = BoundedSolution(
                joints=q.copy(),
                position_error_m=pos,
                rotation_error_rad=rot,
                max_joint_step=delta,
                evaluations=evaluations,
                status=status,
                strategy=strategy,
                progress_fraction=fraction,
            )
            self.diagnostics.append(
                {
                    "status": status,
                    "strategy": strategy,
                    "target_reached": status == "exact",
                    "position_error_m": pos,
                    "rotation_error_rad": rot,
                    "max_joint_step": delta,
                    "evaluations": evaluations,
                    "progress_fraction": fraction,
                }
            )
            return solution

        q = optimize(target, seed)
        if q is None:
            return finish(seed, "hold", "nonfinite_solver", 0.0)
        best = q
        if exact(errors(best)):
            return finish(best, "exact", "original")

        # Accuracy has two separate gates. Adjust their tradeoff instead of
        # only increasing iterations on an already converged weighted optimum.
        weights = (
            (0.05, 0.025) if errors(best)[0] > self.position_tolerance else (0.2, 0.4)
        )
        for weight in weights:
            candidate = optimize(target, best, weight, min(self.max_evaluations, 60))
            if candidate is not None:
                if exact(errors(candidate)):
                    return finish(candidate, "exact", "accuracy_reweighted")
                if max(
                    errors(candidate)[0] / self.position_tolerance,
                    errors(candidate)[1] / self.rotation_tolerance,
                ) < max(
                    errors(best)[0] / self.position_tolerance,
                    errors(best)[1] / self.rotation_tolerance,
                ):
                    best = candidate

        e = errors(best)
        if (
            e[0] <= self.warning_position_limit
            and e[1] <= self.warning_rotation_limit
            and score(e) < score(errors(seed)) - 1e-8
        ):
            fraction = max(0.0, 1.0 - np.sqrt(score(e) / score(errors(seed))))
            return finish(best, "approximate", "bounded_best_effort", float(fraction))

        # A large jump is approached through a reachable intermediate pose,
        # retaining the same output horizon, dt, seed and velocity bounds.
        current = self.fk(seed)
        rotation_delta = Rotation.from_matrix(
            target[:3, :3] @ current[:3, :3].T
        ).as_rotvec()
        for fraction in (0.5, 0.25, 0.125, 0.0625):
            waypoint = current.copy()
            waypoint[:3, 3] += fraction * (target[:3, 3] - current[:3, 3])
            waypoint[:3, :3] = (
                Rotation.from_rotvec(fraction * rotation_delta).as_matrix()
                @ current[:3, :3]
            )
            candidate = optimize(waypoint, seed, budget=min(self.max_evaluations, 60))
            if (
                candidate is not None
                and exact(errors(candidate, waypoint))
                and score(errors(candidate)) < score(errors(seed)) - 1e-8
            ):
                return finish(candidate, "progress", "pose_interpolation", fraction)
        return finish(seed, "hold", "no_admissible_progress", 0.0)
