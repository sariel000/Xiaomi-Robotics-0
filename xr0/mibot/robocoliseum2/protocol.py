"""Official binary request parser. Geometry/limits are bound separately."""

from dataclasses import dataclass
import io
import math

import msgpack
import numpy as np
from PIL import Image

from .contract import PROFILES
from .prompt import resize_image

CAMERAS = ("head", "hand_left", "hand_right")
IDENTITIES = {
    "g1_op": ("a2d_sim", "zhiyuan_gripper_omnipicker"),
    "g2_op": ("g2a_sim", "zhiyuan_gripper_omnipicker"),
    "g2_crsb90d_manip": ("g2a_sim", "zhiyuan_gripper_ctek90d"),
    "g2_crsb90d_wbc": ("g2a_sim", "zhiyuan_gripper_ctek90d"),
    "g2_wuji": ("g2a_sim", "wuji"),
    "arx": ("arx_sim", "arx_gripper"),
    "arx_sim": ("arx_sim", "arx_gripper"),
    "aloha": ("agilex_sim", "agilex_gripper"),
    "aloha_sim": ("agilex_sim", "agilex_gripper"),
}

# LEGACY_COMPAT: audited main62 identities before the final complete wire tags.
# Keep audited legacy wire identities available for older evaluator clients.
LEGACY_IDENTITIES = {
    ("G1_omnipicker", ""): IDENTITIES["g1_op"],
    ("G2_omnipicker", ""): IDENTITIES["g2_op"],
    **{
        (robot, ee): IDENTITIES[profile]
        for robot, profile in (
            ("arx_sim", "arx_sim"),
            ("agilex_sim", "aloha_sim"),
            ("arx", "arx_sim"),
            ("agilex", "aloha_sim"),
        )
        for ee in ("", None)
    },
}


def canonical_identity(params):
    """Resolve audited spellings only; task selection remains independent."""
    robot, ee = params.get("robot_type"), params.get("ee_type", "")
    if not isinstance(robot, str) or (ee is not None and not isinstance(ee, str)):
        raise ValueError("Robot/effector identity must be string labels")
    identity = (robot, ee)
    if identity in LEGACY_IDENTITIES:
        return LEGACY_IDENTITIES[identity]
    # Only the audited g2a_sim client with ee_type absent may use hand width to
    # constrain its end effector. Width alone never selects manipulator or WBC.
    if robot == "g2a_sim" and "ee_type" not in params:
        states = params.get("states")
        hands = states.get("gripper_states") if isinstance(states, dict) else None
        if (
            not isinstance(hands, (list, tuple, np.ndarray))
            or np.ndim(hands) != 1
            or len(hands) not in (2, 40)
        ):
            raise ValueError(
                "Legacy g2a_sim missing ee_type requires 2 or 40 gripper states"
            )
        return IDENTITIES["g2_wuji" if len(hands) == 40 else "g2_crsb90d_manip"]
    return identity


def _hook(obj):
    def get(key, default=None):
        return obj.get(key, obj.get(key.encode(), default))

    if get("__ndarray__") is not None or get("nd") is True:
        dtype = np.dtype(get("dtype", get("type")))
        shape, data = tuple(get("shape")), get("data")
        if (
            dtype.kind not in "biuf"
            or dtype.itemsize > 8
            or any(type(n) is not int or n < 0 for n in shape)
        ):
            raise ValueError("Unsupported wire ndarray")
        if not isinstance(data, bytes) or math.prod(shape) * dtype.itemsize != len(
            data
        ):
            raise ValueError("Wire ndarray size mismatch")
        return np.frombuffer(data, dtype=dtype).reshape(shape).copy()
    if get("__npgeneric__") is not None or get("nd") is False:
        dtype, data = np.dtype(get("dtype", get("type"))), get("data")
        if (
            dtype.kind not in "biuf"
            or dtype.itemsize > 8
            or not isinstance(data, bytes)
            or len(data) != dtype.itemsize
        ):
            raise ValueError("Unsupported wire scalar")
        return np.frombuffer(data, dtype=dtype, count=1)[0].item()
    return {k.decode("utf-8") if isinstance(k, bytes) else k: v for k, v in obj.items()}


def unpack(payload):
    return msgpack.unpackb(payload, raw=False, object_hook=_hook, strict_map_key=False)


def pack(value):
    def default(item):
        if isinstance(item, np.ndarray):
            if item.dtype.kind not in "biuf" or item.dtype.itemsize > 8:
                raise ValueError("Unsupported response array dtype")
            return {
                "nd": True,
                "type": item.dtype.str,
                "shape": item.shape,
                "data": item.tobytes(),
            }
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(type(item).__name__)

    return msgpack.packb(value, default=default, use_bin_type=True)


def decode_image(entry):
    if not isinstance(entry, dict) or entry.get("encoding", "JPEG").upper() not in (
        "JPEG",
        "JPG",
    ):
        raise ValueError("JPEG image entry required")
    if not isinstance(entry.get("image_data"), bytes):
        raise ValueError("JPEG bytes required")
    with Image.open(io.BytesIO(entry["image_data"])) as image:
        if image.format != "JPEG":
            raise ValueError("JPEG payload required")
        if (
            entry.get("width", image.width) != image.width
            or entry.get("height", image.height) != image.height
        ):
            raise ValueError("Declared image dimensions mismatch")
        return image.convert("RGB")


@dataclass
class Observation:
    profile: str
    episode_index: int
    terminal: bool
    instruction: str | None = None
    arms: np.ndarray | None = None
    hands: np.ndarray | None = None
    waist: np.ndarray | None = None
    images: list | None = None
    task_name: str | None = None


def parse_request(request, *, profile):
    """Read only official current RGB/prompt/control state and identity.

    Returns raw wire values. Callers MUST bind clipping/unit conversion before
    model packing, FK and IK. Depth/calibration/end_pose/chassis/task metadata
    are not included in model inputs. Terminal requests never invoke the model.
    """
    p = PROFILES[profile]
    if not isinstance(request, dict) or request.get("method") != "infer":
        raise ValueError("infer request required")
    params = request["params"]
    if canonical_identity(params) != IDENTITIES[profile]:
        raise ValueError("Official robot/effector identity mismatches pinned profile")
    episode, terminal = params["episode_idx"], params["episode_done"]
    task_name = params.get("task_name")
    if task_name is not None and not isinstance(task_name, str):
        raise ValueError("Official task_name must be a string")
    if type(episode) is not int or episode < 0 or type(terminal) is not bool:
        raise ValueError("Explicit episode index/terminal flag required")
    if terminal:
        return Observation(profile, episode, True, task_name=task_name)
    instruction = params["prompt"]
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Nonempty official prompt required")
    states = params["states"]

    def vector(key, width):
        value = np.asarray(states[key], np.float64)
        if value.shape != (width,) or not np.isfinite(value).all():
            raise ValueError(f"Invalid official {key}")
        return value

    arms = vector("arm_joint_states", 2 * p.arm_dof)
    hands = vector("gripper_states", 2 * p.hand_dof)
    waist = vector("waist_joint_states", 5) if p.wbc else None
    images = [resize_image(decode_image(params["images"][key])) for key in CAMERAS]
    return Observation(
        profile, episode, False, instruction, arms, hands, waist, images, task_name
    )
