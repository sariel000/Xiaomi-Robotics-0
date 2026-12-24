"""Identical XR0 three-view prompt and image sizing for training/inference."""

import math


def resize_image(image):
    width, height = image.size
    if min(width, height) <= 0 or max(width, height) / min(width, height) > 200:
        raise ValueError("Unsupported image dimensions/aspect ratio")
    nh, nw = max(32, round(height / 32) * 32), max(32, round(width / 32) * 32)
    if nh * nw > 90000:
        scale = math.sqrt(height * width / 90000)
        nh, nw = max(32, math.floor(height / scale / 32) * 32), max(
            32, math.floor(width / scale / 32) * 32
        )
    # Match the current XR0 io.resize_image min_pixels=32*32 behavior.
    return image.resize((nw, nh))


def messages(group, instruction, images):
    if not isinstance(instruction, str) or not instruction.strip() or len(images) != 3:
        raise ValueError("Task instruction and three RGB views required")
    content = []
    for label, image in zip(
        (
            "The following observations are captured from multiple views.\n# Ego View\n",
            "\n# Left-Wrist View\n",
            "\n# Right-Wrist View\n",
        ),
        images,
        strict=True,
    ):
        content.extend(
            [{"type": "text", "text": label}, {"type": "image", "image": image}]
        )
    content.append(
        {
            "type": "text",
            "text": "\nGenerate robot actions for the task:\ncurrent robot is "
            + group
            + ", "
            + instruction
            + " /no_cot",
        }
    )
    return [
        {"role": "user", "content": content},
        {"role": "assistant", "content": [{"type": "text", "text": "<cot></cot>"}]},
    ]
