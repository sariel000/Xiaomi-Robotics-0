"""Explicit, narrowly scoped physical trials; never promote candidate geometry."""

import json
import os
from pathlib import Path

from .data import sha256


class QualificationScope:
    def __init__(self, manifest, *, binding, router, weights):
        self.path = Path(manifest)
        self.record = json.loads(self.path.read_text())
        r = self.record
        if (
            r["schema"] != "xr0_physical_trial_v1"
            or r["scope"] != "chain_qualification_only"
        ):
            raise ValueError("Explicit physical chain qualification manifest required")
        if r["binding_sha256"] != sha256(binding) or r["routes_sha256"] != router.sha:
            raise ValueError("Physical trial geometry/routes changed")
        exported = json.loads((Path(weights) / "inference_manifest.json").read_text())
        if r["weights_sha256"] != exported["weights"]["sha256"]:
            raise ValueError("Physical trial weights changed")
        audit_path = self.path.parent / r["static_audit_file"]
        if sha256(audit_path) != r["static_audit_sha256"]:
            raise ValueError("Physical trial static audit changed")
        audit = json.loads(audit_path.read_text())
        self.profile, self.task = r["profile"], r["task_name"]
        a = audit["profiles"][self.profile]
        if (
            audit["binding_sha256"] != r["binding_sha256"]
            or not a["arm_fk_passed"]
            or not a["all_control_limits_passed"]
            or not a["hash_in_candidate_allowlist"]
        ):
            raise ValueError("Physical trial needs passing static FK, order and limits")
        worker = r["worker_plan"]
        configured_root = os.environ.get("XR0_QUALIFICATION_WORKER_ROOT")
        if not configured_root or not Path(configured_root).is_absolute():
            raise ValueError(
                "Set XR0_QUALIFICATION_WORKER_ROOT to the absolute worker parent directory"
            )
        worker_root = Path(configured_root).resolve()
        writable_root = Path(worker["independent_writable_root"])
        if (
            worker["robot_entry_sha256"] != a["usd_sha256"]
            or worker_root == Path(worker_root.anchor)
            or not writable_root.is_absolute()
            or worker_root not in writable_root.resolve().parents
            or worker["shared_assets_read_only"] is not True
        ):
            raise ValueError("Physical trial worker asset/ownership binding mismatch")
        entries = router.routes.get(self.task, [])
        if len(entries) != 1 or entries[0]["profile"] != self.profile:
            raise ValueError("Physical trial needs one exact official task/profile")
        self.router = router
        self.sha = router.sha

    def select(self, params):
        selected = self.router.select(params)
        if params.get("task_name") != self.task or selected.profile != self.profile:
            raise ValueError("Request outside physical qualification task/profile")
        return selected


class QualificationSuite:
    """Union of individually pinned trials, never a wildcard deployment gate."""

    def __init__(self, manifest, **options):
        path = Path(manifest)
        self.record = json.loads(path.read_text())
        if self.record.get("schema") == "xr0_physical_trial_v1":
            scopes = [QualificationScope(path, **options)]
        else:
            r = self.record
            if (
                r.get("schema") != "xr0_physical_trial_suite_v1"
                or r.get("scope") != "chain_qualification_only"
                or not 1 <= len(r.get("trials", [])) <= 7
            ):
                raise ValueError("Explicit bounded physical trial suite required")
            scopes = []
            for entry in r["trials"]:
                trial = (path.parent / entry["file"]).resolve()
                if (
                    not trial.is_relative_to(path.parent.resolve())
                    or sha256(trial) != entry["sha256"]
                ):
                    raise ValueError(
                        "Physical suite child manifest changed or escaped its root"
                    )
                scope = QualificationScope(trial, **options)
                if scope.record["weights_sha256"] != r["weights_sha256"]:
                    raise ValueError("Physical suite weights disagree")
                scopes.append(scope)
        self.scopes = {s.task: s for s in scopes}
        if len(self.scopes) != len(scopes):
            raise ValueError("Duplicate physical qualification task")
        self.profiles = tuple(dict.fromkeys(s.profile for s in scopes))
        self.sha = options["router"].sha

    def select(self, params):
        task = params.get("task_name")
        if task not in self.scopes:
            raise ValueError("Request outside physical qualification suite")
        return self.scopes[task].select(params)

    def codec_profile(self, profile):
        if profile not in self.profiles:
            raise ValueError("Codec outside physical qualification suite")
        return profile
