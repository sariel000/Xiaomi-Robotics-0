"""Keep the latest three complete checkpoints plus protected epoch2/4/6."""

import json
from pathlib import Path
import re
import shutil


def prune_checkpoints(output, *, binding, keep_latest=3, protect_epochs=(2, 4, 6)):
    output = Path(output).resolve()
    if type(keep_latest) is not int or keep_latest < 1:
        raise ValueError("Positive complete-checkpoint retention count required")
    if any(type(e) is not int or e < 1 for e in protect_epochs):
        raise ValueError("Protected epochs must be positive integers")
    records = []
    for path in output.iterdir():
        if (
            not re.fullmatch(r"step_[0-9]{9,}", path.name)
            or path.is_symlink()
            or not path.is_dir()
        ):
            continue
        marker = path / "complete.json"
        if not marker.is_file():
            continue
        complete = json.loads(marker.read_text())
        if complete["binding"] != binding:
            raise ValueError("Refusing retention across checkpoint binding mismatch")
        if path.name != f"step_{complete['global_step']:09d}":
            raise ValueError("Checkpoint tag/step mismatch")
        state = complete["sampler"]
        updates = binding["updates_per_epoch"]
        completed_epoch = (
            state["epoch"] + 1 if state["consumed_updates"] == updates else None
        )
        protected = completed_epoch in protect_epochs
        records.append(
            dict(
                path=path,
                step=complete["global_step"],
                epoch=completed_epoch,
                protected=protected,
            )
        )
    records.sort(key=lambda r: r["step"], reverse=True)
    latest = {r["step"] for r in records[:keep_latest]}
    removed, retained = [], []
    for record in records:
        item = {k: v for k, v in record.items() if k != "path"}
        if record["protected"] or record["step"] in latest:
            item["tag"] = record["path"].name
            retained.append(item)
        else:
            # Only complete, matching, ordinary directories created by our run.
            if record["path"].resolve().parent != output:
                raise ValueError("Checkpoint escaped owned run directory")
            shutil.rmtree(record["path"])
            removed.append(record["path"].name)
    result = dict(
        keep_latest=keep_latest,
        protect_epochs=list(protect_epochs),
        retained=retained,
        removed_this_save=removed,
    )
    temporary = output / "retention.json.tmp"
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(output / "retention.json")
    return result
