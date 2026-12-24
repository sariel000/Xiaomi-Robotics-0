"""Exact selected-range XR0 dataset and local-only processor collate."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, default_collate

from .contract import normalize_action, validate_stats, validate_model_inputs
from .data import RangeIndex, action_windows, load_episode, sha256, source_masks
from .prompt import messages, resize_image


class RoboColiseum2Dataset(Dataset):
    def __init__(self, index_path, stats_path, *, episode_cache=8):
        self.index_path = Path(index_path)
        self.index = json.loads(self.index_path.read_text())
        self.stats = json.loads(Path(stats_path).read_text())
        if (
            self.index["schema"] != "xr0_source_v2_index_v1"
            or not self.index["source_main_hash_verified"]
            or self.stats["schema"] != "xr0_source_v2_action_stats_v1"
            or self.stats["index_sha256"] != sha256(self.index_path)
            or self.stats["state_normalization"] != "none"
        ):
            raise ValueError("XR0 verified index/statistics binding required")
        self.root = Path(self.index["source_root"])
        self.profiles = {p["task"]: p for p in self.index["profiles"]}
        for p in self.profiles.values():
            if (
                sha256(self.root / p["task"] / "meta/info.json")
                != p["source_info_sha256"]
            ):
                raise ValueError("Source metadata changed")
            group = self.stats["groups"][p["norm_group"]]
            validate_stats(group["mean"], group["std"])
            for key, mask in zip(("state_mask", "action_mask"), source_masks(p)):
                if not np.array_equal(group[key], mask):
                    raise ValueError("Profile/statistics mask mismatch")
        self.episodes = self.index["episodes"]
        self.ranges = RangeIndex(self.episodes)
        if not len(self.ranges) or len(self.ranges) != self.index["sampleable_starts"]:
            raise ValueError("Index sample count mismatch")
        if type(episode_cache) is not int or episode_cache < 1:
            raise ValueError("Positive episode cache required")
        self._read = lru_cache(maxsize=episode_cache)(self._load)

    def __len__(self):
        return len(self.ranges)

    def _load(self, ei):
        episode = self.episodes[ei]
        return load_episode(self.root, episode, self.profiles[episode["task"]])

    def images(self, ei, frame):
        from decord import VideoReader

        episode = self.episodes[ei]
        images = []
        for video in episode["videos"]:
            reader = VideoReader(
                str(self.root / episode["task"] / video["path"]), num_threads=1
            )
            if abs(reader.get_avg_fps() - 30) > 0.01:
                raise ValueError("Video fps mismatch")
            index = video["start_frame"] + frame
            if not 0 <= index < len(reader):
                raise ValueError("Video frame missing; no silent substitution")
            images.append(
                resize_image(Image.fromarray(reader[index].asnumpy()).convert("RGB"))
            )
        if len(images) != 3:
            raise ValueError("Three source views required")
        return images

    def __getitem__(self, index):
        ei, frame = self.ranges.locate(index)
        episode = self.episodes[ei]
        profile = self.profiles[episode["task"]]
        try:
            prepared = self._read(ei)
            action, mask = action_windows(prepared, np.array([frame]))
            stats = self.stats["groups"][profile["norm_group"]]
            action = normalize_action(action[0], stats["mean"], stats["std"], mask[0])
            return dict(
                messages=messages(
                    profile["norm_group"],
                    episode["instruction"],
                    self.images(ei, frame),
                ),
                state=torch.from_numpy(prepared["state"][frame : frame + 1].copy()),
                action=torch.from_numpy(action),
                action_mask=torch.from_numpy(mask[0]),
                sample_id=int(index),
                norm_group=profile["norm_group"],
            )
        except Exception as exc:
            raise RuntimeError(
                f"XR0 source error {episode['task']}:{episode['episode_index']}:{frame}"
            ) from exc


class RoboColiseum2Collate:
    def __init__(self, processor_path):
        from transformers import AutoProcessor

        self.processor = AutoProcessor.from_pretrained(
            processor_path, local_files_only=True, trust_remote_code=False
        )
        self.processor.tokenizer.padding_side = "right"

    def __call__(self, items):
        inputs = self.processor.apply_chat_template(
            [item["messages"] for item in items],
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            padding=True,
            images_kwargs={"do_resize": False},
        )
        inputs.update(
            default_collate(
                [{k: v for k, v in item.items() if k != "messages"} for item in items]
            )
        )
        validate_model_inputs(inputs)
        return inputs
