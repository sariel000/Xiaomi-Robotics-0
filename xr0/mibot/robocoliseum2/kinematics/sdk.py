# Portions derived from Genie Sim's hard_ik.py.
# Copyright (c) 2023-2026, AgiBot Inc. All Rights Reserved.
# Author of the upstream implementation: Genie Sim Team
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. A copy is available at https://mozilla.org/MPL/2.0/.

"""Official ik_solver 0.4.3 adapter with XR0 geometry and control guards.

Genie Sim reference: source/geniesim_benchmark/src/geniesim_benchmark/utils/
hard_ik.py at 686cac7e396f79af4843717570e6a919d575258d.
The earlier Apache-2.0 adapter attribution is recorded in THIRD_PARTY_NOTICES.md.
The native wheel owns arm FK and pose optimization. Python only exports the
already bound chains and checks results. There is no SciPy solver fallback.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
from pathlib import Path
import tempfile
import threading
import warnings
import xml.etree.ElementTree as ET

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from .bounded import BoundedArm
from .urdf import IKError, transform, vector

BACKEND = "main_ik_solver_0.4.3"
POLICY_VERSION = "xr0_main_sdk_guarded_ik_v1"
CORE_HASHES = {
    "cp311": "2d1ba9e22cc798aaaf7a65f015cef7255524d541166a615e541216de8df7ce23",
    "cp312": "64b16b265690f101af21ce546ce770ff9ec002410f4daafe80211c2cc6ac54d7",
}


def dependency_identity():
    """Verify the actual loaded core against the frozen official main wheel."""
    import sys

    try:
        import ik_solver

        version = importlib.metadata.version("ik_solver")
    except (ImportError, importlib.metadata.PackageNotFoundError) as exc:
        raise IKError(
            "Official ik_solver 0.4.3 and native libraries required; no fallback"
        ) from exc
    abi = f"cp{sys.version_info.major}{sys.version_info.minor}"
    core = Path(ik_solver.__file__).parent / "_core.so"
    digest = hashlib.sha256(core.read_bytes()).hexdigest()
    if version != "0.4.3" or CORE_HASHES.get(abi) != digest:
        raise IKError(
            f"Unbound official IK binary: version={version}, abi={abi}, core={digest}"
        )
    return dict(
        backend=BACKEND,
        version=version,
        python_abi=abi,
        core_sha256=digest,
        main_commit="686cac7e396f79af4843717570e6a919d575258d",
    )


class SDKArmIK(BoundedArm):
    """Use native SDK FK/IK; retain measured-seed continuity and warning policy.

    The SDK public API has no dynamic-bound setter. A native solver is therefore
    built from the same chain with the caller's local bounds for each control
    step, and reused for that step's retries. No solved joint is clipped.
    """

    def __init__(self, spec, **options):
        super().__init__(spec, **options)
        self.diagnostics = []
        self.rejected_candidates = 0
        self.sdk_calls = 0
        self.backend_identity = None
        self._spec = spec
        self._sdk = None
        self._local_sdk = None
        self._local_bounds = None
        self._lock = threading.RLock()

    def __deepcopy__(self, memo):
        # Native optimizers and locks must never be shared between requests.
        result = type(self).__new__(type(self))
        memo[id(self)] = result
        for key, value in self.__dict__.items():
            if key == "_lock":
                value = threading.RLock()
            elif key in ("_sdk", "_local_sdk", "_local_bounds", "backend_identity"):
                value = None
            elif key in ("sdk_calls", "rejected_candidates"):
                value = 0
            elif key == "diagnostics":
                value = []
            else:
                value = copy.deepcopy(value, memo)
            setattr(result, key, value)
        return result

    def _ensure_sdk(self):
        if self._sdk is not None:
            return
        identity = dependency_identity()
        version = identity["version"]
        robot = ET.Element("robot", name="xr0_bound_arm")
        ET.SubElement(robot, "link", name=self.root)
        for joint in self._spec["joints"]:
            ET.SubElement(robot, "link", name=joint["child"])
            element = ET.SubElement(
                robot, "joint", name=joint["name"], type=joint["type"]
            )
            ET.SubElement(element, "parent", link=joint["parent"])
            ET.SubElement(element, "child", link=joint["child"])
            origin = np.asarray(joint["origin"])
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Gimbal lock detected")
                rpy = Rotation.from_matrix(origin[:3, :3]).as_euler("xyz")
            ET.SubElement(
                element,
                "origin",
                xyz=" ".join(map(str, origin[:3, 3])),
                rpy=" ".join(map(str, rpy)),
            )
            if joint["type"] != "fixed":
                ET.SubElement(element, "axis", xyz=" ".join(map(str, joint["axis"])))
                ET.SubElement(
                    element,
                    "limit",
                    lower=str(joint["lower"]),
                    upper=str(joint["upper"]),
                    effort="0",
                    velocity=str(joint["velocity"]),
                )
        # A single-arm model is sufficient for each Solver. LEFT_ARM is the SDK
        # model part key, including for the physically right arm exported here.
        # Active joint names/order and the chain identify the physical arm.
        config = {
            "limit_way": "urdf",
            "optimizer": {
                "initial_step": 1e-4,
                "xtol_rel": 1e-10,
                "ftol_rel": 1e-12,
                "maxeval": 2000,
                "maxtime": 0.1,
                "gradient_eps": 1e-6,
            },
            "objectives": {
                "cartesian_space": [
                    {
                        "name": "end_effector",
                        "position": {"weight": 1.0, "use_groove": True},
                        "orientation": {"weight": 1.0, "use_groove": True},
                    }
                ],
                "joint_space": {
                    "weights": {f"joint_{i+1}": 1.0 for i in range(self.dof)}
                },
            },
            "active_joints": {"left_arm": list(self.joint_names)},
            "target_links": {"left_arm": {"base": self.root, "target": [self.tip]}},
        }
        urdf_bytes = ET.tostring(robot, encoding="utf-8")
        yaml_bytes = yaml.safe_dump(config, sort_keys=False).encode()
        self._urdf_bytes, self._yaml_bytes = urdf_bytes, yaml_bytes
        sdk = self._construct_sdk(urdf_bytes)
        self._sdk = sdk
        self.backend_identity = {
            "backend": BACKEND,
            "version": version,
            "core_sha256": identity["core_sha256"],
            "python_abi": identity["python_abi"],
            "exported_urdf_sha256": hashlib.sha256(urdf_bytes).hexdigest(),
            "solver_yaml_sha256": hashlib.sha256(yaml_bytes).hexdigest(),
            "root": self.root,
            "tip": self.tip,
            "joint_names": list(self.joint_names),
            "local_bounds_policy": "native_urdf_bounds_intersect_limits_seed_step_velocity_dt",
            "optimizer_maxeval": 2000,
            "optimizer_maxtime_s": 0.1,
            "native_attempts": 4,
            "restart_rng_seed": 0,
        }

    def _construct_sdk(self, urdf_bytes):
        import ik_solver

        try:
            with tempfile.TemporaryDirectory(prefix="xr0-main-ik-") as directory:
                urdf, settings = (
                    Path(directory) / "arm.urdf",
                    Path(directory) / "solver.yaml",
                )
                urdf.write_bytes(urdf_bytes)
                settings.write_bytes(self._yaml_bytes)
                sdk = ik_solver.Solver(
                    ik_solver.RobotPart.LEFT_ARM, str(urdf), str(settings)
                )
                sdk.set_debug_mode(False)
                return sdk
        except Exception as exc:
            raise IKError(
                f"main ik_solver construction failed for bound arm {self.tip}: {exc}"
            ) from exc

    def _local_solver(self, lower, upper):
        if self._local_bounds is not None and all(
            np.array_equal(a, b) for a, b in zip(self._local_bounds, (lower, upper))
        ):
            return self._local_sdk
        tree = ET.fromstring(self._urdf_bytes)
        indices = {name: i for i, name in enumerate(self.joint_names)}
        for joint in tree.findall("joint"):
            if joint.get("name") in indices:
                i = indices[joint.get("name")]
                joint.find("limit").set("lower", str(lower[i]))
                joint.find("limit").set("upper", str(upper[i]))
        self._local_sdk = self._construct_sdk(ET.tostring(tree, encoding="utf-8"))
        self._local_bounds = (lower.copy(), upper.copy())
        return self._local_sdk

    def fk(self, joints):
        q = vector(joints, self.dof, "SDK FK joints")
        with self._lock:
            self._ensure_sdk()
            try:
                result = np.asarray(self._sdk.compute_fk(q), dtype=np.float64).reshape(
                    4, 4
                )
            except Exception as exc:
                raise IKError(f"main ik_solver FK failed: {exc}") from exc
            return transform(result, "SDK FK pose").copy()

    def _optimize_pose(self, goal, initial, lower, upper, *, weight, budget):
        self._ensure_sdk()
        sdk = self._local_solver(lower, upper)
        initial = vector(initial, self.dof, "SDK seed")

        def errors(q):
            actual = self.fk(q)
            return (
                float(np.linalg.norm(actual[:3, 3] - goal[:3, 3])),
                float(
                    Rotation.from_matrix(goal[:3, :3] @ actual[:3, :3].T).magnitude()
                ),
            )

        def score(error):
            return (error[0] / self.position_tolerance) ** 2 + (
                error[1] / self.rotation_tolerance
            ) ** 2

        best, best_error, calls = initial.copy(), errors(initial), 0
        generator = np.random.default_rng(0)
        # Same deterministic four native starts as main's HardIKFKSolver._solve.
        # Clipping is only for restart seeds, never for an emitted IK solution.
        for attempt in range(4):
            seed = (
                initial
                if attempt == 0
                else np.clip(
                    initial + generator.uniform(-0.6, 0.6, self.dof), lower, upper
                )
            )
            sdk.sync_target_with_joints(seed)
            sdk.update_target_mat(goal[:3, 3], goal[:3, :3])
            try:
                candidate = vector(sdk.solve(), self.dof, "SDK IK result")
            except Exception as exc:
                raise IKError(f"main ik_solver IK failed: {exc}") from exc
            self.sdk_calls += 1
            calls += 1
            if np.any(candidate < lower) or np.any(candidate > upper):
                self.rejected_candidates += 1
                continue
            error = errors(candidate)
            if (
                error[0] <= self.position_tolerance
                and error[1] <= self.rotation_tolerance
            ):
                return candidate.copy(), calls
            if score(error) < score(best_error):
                best, best_error = candidate.copy(), error
        return best, calls

    def solve(self, target, measured_seed, *, dt=None):
        with self._lock:
            solution = BoundedArm.solve(self, target, measured_seed, dt=dt)
            record = self.diagnostics[-1]
            if record["strategy"] == "accuracy_reweighted":
                record["strategy"] = "native_restart"  # SDK YAML weights stay fixed.
            record.update(backend=BACKEND, evaluations_unit="native_solve_calls")
            return solution
