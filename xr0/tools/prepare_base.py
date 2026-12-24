"""Download a revision-pinned base without executing its remote Python code."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="XiaomiRobotics/Xiaomi-Robotics-0-Pretrain")
    parser.add_argument(
        "--revision", required=True, help="Full immutable HF commit SHA"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    if len(args.revision) != 40 or any(
        c not in "0123456789abcdef" for c in args.revision
    ):
        parser.error("--revision must be a full lowercase commit SHA")

    from huggingface_hub import HfApi, snapshot_download

    info = HfApi().model_info(args.repo, revision=args.revision, files_metadata=True)
    if info.sha != args.revision:
        raise ValueError("Hub resolved a different revision")
    args.output.mkdir(parents=True, exist_ok=True)
    inventory = []
    for item in info.siblings:
        lfs_sha = getattr(item.lfs, "sha256", None) if item.lfs else None
        inventory.append(
            {"path": item.rfilename, "bytes": item.size, "lfs_sha256": lfs_sha}
        )
    write_json(
        args.output / "download_plan.json",
        {
            "repo": args.repo,
            "revision": info.sha,
            "files": inventory,
            "total_bytes": sum(item["bytes"] or 0 for item in inventory),
            "remote_code_executed": False,
        },
    )
    print(f"Pinned {args.repo}@{info.sha}; files={len(inventory)}", flush=True)
    snapshot_download(
        args.repo,
        revision=args.revision,
        local_dir=args.output,
        ignore_patterns=["*.safetensors"] if args.metadata_only else None,
        max_workers=2,
        headers={"Accept-Encoding": "identity"},
    )
    files = []
    for item in inventory:
        if args.metadata_only and item["path"].endswith(".safetensors"):
            continue
        path = args.output / item["path"]
        if not path.is_file() or path.stat().st_size != item["bytes"]:
            raise ValueError(f"Missing or wrong-sized asset: {item['path']}")
        digest = sha256(path)
        if item["lfs_sha256"] and digest != item["lfs_sha256"]:
            raise ValueError(f"LFS SHA mismatch: {item['path']}")
        files.append({**item, "sha256": digest})

    if not args.metadata_only:
        from safetensors import safe_open

        tensors = {}
        for path in sorted(args.output.glob("*.safetensors")):
            with safe_open(path, framework="pt", device="cpu") as stream:
                for key in stream.keys():
                    if key in tensors:
                        raise ValueError(f"Duplicate tensor: {key}")
                    view = stream.get_slice(key)
                    tensors[key] = {
                        "shape": list(view.get_shape()),
                        "dtype": view.get_dtype(),
                        "file": path.name,
                    }
        index = json.loads((args.output / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        if set(tensors) != set(index) or any(
            tensors[k]["file"] != index[k] for k in tensors
        ):
            raise ValueError("Tensor inventory differs from weight index")
        write_json(args.output / "tensor_inventory.json", tensors)
        print(
            f"Verified {len(tensors)} tensors without materializing model weights",
            flush=True,
        )
    write_json(
        args.output
        / ("metadata_manifest.json" if args.metadata_only else "base_manifest.json"),
        {
            "repo": args.repo,
            "revision": info.sha,
            "status": "metadata_only" if args.metadata_only else "download_verified",
            "remote_code_executed": False,
            "files": files,
        },
    )
    print("Asset verification complete:", args.output, flush=True)


if __name__ == "__main__":
    main()
