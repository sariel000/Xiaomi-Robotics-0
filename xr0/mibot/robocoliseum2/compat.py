"""Final wire identities and explicitly marked legacy unit adaptation."""

from copy import deepcopy
import logging

import numpy as np

from .protocol import canonical_identity, IDENTITIES


def adapt_request(params, *, legacy_g1_relabel_120=False):
    identity = canonical_identity(params)
    wire_identity = (params.get("robot_type"), params.get("ee_type", ""))
    info = dict(
        wire_robot_type=wire_identity[0],
        wire_ee_type=wire_identity[1],
        canonical_robot_type=identity[0],
        canonical_ee_type=identity[1],
        hand_encoding="negative_radians_or_profile_native",
    )
    adapted = dict(params, robot_type=identity[0], ee_type=identity[1])
    info["legacy_identity_alias"] = identity != wire_identity or "ee_type" not in params
    # LEGACY_COMPAT: old tagged G1 used the SAME final identity with 0..120
    # observations and 0..1 actions. Never infer this from zero/sign/overlimit.
    # remove this branch, CLI flag, result inverse and
    # dedicated tests together; final G1 negative-radian path must remain.
    if legacy_g1_relabel_120 and wire_identity == IDENTITIES["g1_op"]:
        hands = np.asarray(params.get("states", {}).get("gripper_states"), dtype=float)
        if hands.shape != (2,) or not np.isfinite(hands).all():
            raise ValueError("Legacy tagged G1 requires two finite gripper states")
        native = 0.78 * (0.78 - hands / 120.0)
        bounded = np.clip(native, 0.0, 0.785)
        adapted = deepcopy(adapted)
        adapted["states"]["gripper_states"] = (-bounded).tolist()
        info.update(
            hand_encoding="legacy_g1_relabel_120",
            observation_saturation_lossy=bool(np.any((hands <= 0) | (hands >= 120))),
            legacy_gripper_clips=[],
        )
        for i in np.flatnonzero(native != bounded):
            item = dict(
                channel="legacy_g1_effector_observation",
                side=("left", "right")[i],
                joint=("idx41_gripper_l_outer_joint1", "idx81_gripper_r_outer_joint1")[
                    i
                ],
                raw=float(native[i]),
                bounded=float(bounded[i]),
                delta=float(bounded[i] - native[i]),
            )
            info["legacy_gripper_clips"].append(item)
            logging.getLogger("xr0.robocoliseum2").warning("joint_limit_clip %s", item)
    return adapted, info


def adapt_result(result, info):
    # LEGACY_COMPAT: inverse for the explicit old
    # tagged-G1 service only. Final wire actions already use negative radians.
    if info["hand_encoding"] != "legacy_g1_relabel_120":
        return result
    adapted = deepcopy(result)
    for side in ("left", "right"):
        native = -np.asarray(result[side + "_effector"], dtype=float)
        adapted[side + "_effector"] = (1.0 - native / 0.78).tolist()
    return adapted
