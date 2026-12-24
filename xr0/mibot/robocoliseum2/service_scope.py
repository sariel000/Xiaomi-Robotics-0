"""Explicit service-only scope extension; historical evaluation plans stay frozen."""

import json
from pathlib import Path

import yaml

from .data import sha256
from .evaluation import EvaluationScope
from .routing import TaskRouter

ADDITIONAL_TASKS = frozenset(
    (
        "cloth_hanger",
        "drawstring_bag",
        "fold_cloth",
        "rubik_cube_solve_2turn",
        "wok_flip",
    )
)


class ExtendedServiceScope:
    def __init__(self, manifest, *, binding, router, weights):
        path = Path(manifest).resolve()
        self.record = r = json.loads(path.read_text())
        if (
            r.get("schema") != "xr0_service_scope_extension_v1"
            or r.get("scope") != "service_adaptation_only"
        ):
            raise ValueError("Explicit service adaptation extension required")

        def bound(ref):
            file = (path.parent / ref["file"]).resolve()
            if not file.is_relative_to(path.parent) or sha256(file) != ref["sha256"]:
                raise ValueError("Service extension file changed or escaped root")
            return file

        base_router = TaskRouter(bound(r["base_routes"]))
        base = EvaluationScope(
            bound(r["base_evaluation"]),
            binding=binding,
            router=base_router,
            weights=weights,
        )
        if (
            r["routes_sha256"] != router.sha
            or r["binding_sha256"] != sha256(binding)
            or r["weights_sha256"] != base.record["weights_sha256"]
            or r["stats_sha256"] != base.record["stats_sha256"]
        ):
            raise ValueError("Service extension model/routes/geometry identity changed")
        for task, entries in base_router.routes.items():
            if router.routes.get(task) != entries:
                raise ValueError("Service extension changed an existing route")
        additions = r["additions"]
        if (
            len(additions) != 5
            or {a["task_name"] for a in additions} != ADDITIONAL_TASKS
            or set(router.routes) - set(base_router.routes) != ADDITIONAL_TASKS
        ):
            raise ValueError(
                "Service extension must contain exactly the five reviewed tasks"
            )
        self.scopes = set(base.scopes)
        for a in additions:
            task = a["task_name"]
            source = yaml.safe_load(bound(a["official_config"]).read_text())
            declared = source.get("benchmark", {}).get(
                "task_name", source.get("task_name")
            )
            if declared != task or a["profile"] != "g2_wuji":
                raise ValueError("Service extension official task/profile mismatch")
            selected = router.select(
                dict(task_name=task, robot_type="g2a_sim", ee_type="wuji")
            )
            if (
                selected.profile != a["profile"]
                or selected.source != "official_task_name"
            ):
                raise ValueError("Service extension needs exact Wuji task routing")
            self.scopes.add((task, a["profile"]))
        # Hash all frozen source references as provenance; no user input fields added.
        for ref in r["official_sources"]:
            bound(ref)
        self.router, self.sha, self.profiles = router, router.sha, base.profiles

    def select(self, params):
        selected = self.router.select(params)
        if (params.get("task_name"), selected.profile) not in self.scopes:
            raise ValueError("Request outside extended service scope")
        return selected

    def codec_profile(self, profile):
        if profile not in self.profiles:
            raise ValueError("Codec outside extended service scope")
        return profile
