# Portions adapted from OpenWAM's urdf_ik.py.
# Copyright 2026 OpenWAM Official Team
# SPDX-License-Identifier: Apache-2.0

"""Parse and validate the joint-chain geometry used by the native IK solver."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


class IKError(ValueError):
    """Invalid mapping or a target that fails the configured acceptance checks."""


def vector(value, size, name):
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (size,) or not np.isfinite(arr).all():
        raise IKError(f"{name} must be finite ({size},)")
    return arr


def transform(value, name="transform"):
    t = np.asarray(value, dtype=np.float64)
    if t.shape != (4, 4) or not np.isfinite(t).all():
        raise IKError(f"{name} must be a finite 4x4 matrix")
    r = t[:3, :3]
    if (
        not np.allclose(t[3], [0, 0, 0, 1], atol=1e-8)
        or not np.allclose(r.T @ r, np.eye(3), atol=1e-7)
        or not np.isclose(np.linalg.det(r), 1, atol=1e-7)
    ):
        raise IKError(f"{name} must be a rigid SE(3) transform")
    return t


def _origin(joint):
    origin = joint.find("origin")
    t = np.eye(4)
    if origin is not None:
        xyz = vector(np.fromstring(origin.get("xyz", "0 0 0"), sep=" "), 3, "URDF xyz")
        rpy = vector(np.fromstring(origin.get("rpy", "0 0 0"), sep=" "), 3, "URDF rpy")
        t[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
        t[:3, 3] = xyz
    return t


def extract_chain(tree, root, tip):
    """Preserve fixed joints, including mounts before/after moving joints."""
    links = {l.get("name") for l in tree.findall("link")}
    if root not in links or tip not in links:
        raise IKError(f"unknown URDF root/tip {root!r}/{tip!r}")
    by_child = {}
    for joint in tree.findall("joint"):
        child = joint.find("child").get("link")
        if child in by_child:
            raise IKError(f"multiple parent joints for {child}")
        by_child[child] = joint
    joints, seen = [], set()
    current = tip
    while current != root:
        if current in seen or current not in by_child:
            raise IKError(f"{tip} is not a descendant of {root}")
        seen.add(current)
        j = by_child[current]
        kind = j.get("type")
        if (
            kind not in ("fixed", "revolute", "prismatic")
            or j.find("mimic") is not None
        ):
            raise IKError(f"unsupported chain joint {j.get('name')}: {kind}/mimic")
        entry = {
            "name": j.get("name"),
            "type": kind,
            "parent": j.find("parent").get("link"),
            "child": current,
            "origin": _origin(j).tolist(),
        }
        if kind != "fixed":
            axis = j.find("axis")
            a = vector(
                np.fromstring(
                    axis.get("xyz", "1 0 0") if axis is not None else "1 0 0", sep=" "
                ),
                3,
                "axis",
            )
            if np.linalg.norm(a) < 1e-8:
                raise IKError("zero joint axis")
            limit = j.find("limit")
            if limit is None:
                raise IKError(f"missing limits: {j.get('name')}")
            entry.update(
                axis=(a / np.linalg.norm(a)).tolist(),
                lower=float(limit.get("lower")),
                upper=float(limit.get("upper")),
                velocity=float(limit.get("velocity")),
            )
        joints.append(entry)
        current = entry["parent"]
    return {"root": root, "tip": tip, "joints": list(reversed(joints))}


class ArmGeometry:
    """Validated joint-chain geometry and joint bounds for native SDK calls."""

    def __init__(self, spec, *, max_joint_step=0.35):
        self.root, self.tip = spec["root"], spec["tip"]
        self.chain = []
        moving = []
        current = self.root
        for j in spec["joints"]:
            if j["parent"] != current or j["type"] not in (
                "fixed",
                "revolute",
                "prismatic",
            ):
                raise IKError("invalid chain topology/type")
            origin = transform(j["origin"], "joint origin").copy()
            kind = j["type"]
            axis = vector(j["axis"], 3, "axis") if kind != "fixed" else None
            if axis is not None and not np.isclose(np.linalg.norm(axis), 1, atol=1e-7):
                raise IKError("axis must be normalized")
            self.chain.append((origin, kind, axis))
            if kind != "fixed":
                moving.append(j)
            current = j["child"]
        if (
            current != self.tip
            or not moving
            or len({j["name"] for j in moving}) != len(moving)
        ):
            raise IKError("invalid tip/joint names")
        self.joint_names = tuple(j["name"] for j in moving)
        self.lower = np.asarray([j["lower"] for j in moving], dtype=float)
        self.upper = np.asarray([j["upper"] for j in moving], dtype=float)
        self.velocity = np.asarray([j["velocity"] for j in moving], dtype=float)
        if (
            not np.isfinite([self.lower, self.upper, self.velocity]).all()
            or np.any(self.lower >= self.upper)
            or np.any(self.velocity <= 0)
            or not np.isfinite(max_joint_step)
            or max_joint_step <= 0
        ):
            raise IKError("invalid joint limits or maximum step")
        self.max_joint_step = float(max_joint_step)

    @property
    def dof(self):
        return len(self.joint_names)
