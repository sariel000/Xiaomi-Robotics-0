"""Immutable fixed-suite plans, separate from the seven-trial qualification gate."""

import json
import math
from pathlib import Path
import re
import subprocess

import yaml

from .data import sha256
from .protocol import IDENTITIES
from .routing import TaskRouter

CONFIG_ROOT = Path("source/geniesim_benchmark/src/geniesim_benchmark")
SMALL = {
    "g1_op": "g1_crsemb_hang_cups_on_cup_tree",
    "g2_op": "g2op_crsemb_hang_cups_on_cup_tree",
    "g2_crsb90d_manip": "g2crsb90d_finemanip_insert_building_block",
    "g2_crsb90d_wbc": "g2crsb90d_wbc_pick_up_trash",
    "g2_wuji": "g2crsbwuji_dexmanip_take_the_scissors",
    "arx_sim": "arxone_crsemb_hang_cups_on_cup_tree",
    "aloha_sim": "agilex_crsemb_hang_cups_on_cup_tree",
}
COUNTS = {"small7": (7, 7), "medium45": (45, 46), "full410": (410, 415)}


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def scope_health(scope, *, qualification_manifest=None, evaluation_manifest=None):
    """Build manifest identities before expensive model loading, for either mode."""
    if qualification_manifest and evaluation_manifest:
        raise ValueError("Only one physical manifest mode may be selected")
    return dict(
        physical_qualification=(
            scope.record if scope and qualification_manifest else None
        ),
        fixed_evaluation=scope.record if scope and evaluation_manifest else None,
        qualification_manifest_sha256=(
            sha256(qualification_manifest) if qualification_manifest else None
        ),
        evaluation_manifest_sha256=(
            sha256(evaluation_manifest) if evaluation_manifest else None
        ),
    )


def basename(value):
    if not isinstance(value, str) or not re.fullmatch(
        r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", value
    ):
        raise ValueError("Simple isolated name required")
    return value


def variant_count(generalization):
    """Mirror the frozen generator's enabled dimensions, not recording settings."""
    supported = {
        "lights",
        "init_base",
        "init_joint",
        "material",
        "joint_pd",
        "camera",
        "instruction",
        "hdr_texture",
    }
    if set(generalization) - supported:
        raise ValueError("Unknown generalization dimension; review official generator")
    dimensions = [
        v
        for k, v in generalization.items()
        if k not in ("camera", "instruction", "lights", "hdr_texture")
    ]
    dimensions += list(generalization.get("camera", {}).values())
    lights = generalization.get("lights", {})
    if lights.get("temperature") or lights.get("intensity"):
        dimensions.append(lights)
    return math.prod(
        v["num"] for v in dimensions if v.get("enable") and v.get("num", 0) >= 1
    )


def build_plan(main, catalog, routes, suite, run_id):
    main, catalog, routes = Path(main), Path(catalog), Path(routes)
    basename(run_id)
    expected = COUNTS[suite]
    route_data = json.loads(routes.read_text())
    router = TaskRouter(routes)
    commit = subprocess.check_output(
        ["git", "-C", str(main), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != route_data["source_main_commit"]:
        raise ValueError("Official main commit differs from frozen routes")
    tasks = {t["alias"]: t for t in route_data["tasks"]}
    entries = json.loads(catalog.read_text())["entries"]
    if (
        len(entries) != 45
        or len({e["task_alias"] for e in entries}) != 45
        or set(tasks) != {e["task_alias"] for e in entries}
    ):
        raise ValueError("Catalog must match all 45 frozen evaluation aliases")
    sources = {}

    def bind(rel, digest=None):
        path = main / rel
        if not path.resolve().is_relative_to(main.resolve()):
            raise ValueError("Official source path escaped root")
        actual = sha256(path)
        if digest is not None and digest != actual:
            raise ValueError("Official source changed: " + str(rel))
        sources[str(rel)] = actual
        return path

    bind(
        Path(route_data["request_constructor_path"]),
        route_data["request_constructor_sha256"],
    )
    bind(
        Path(route_data["wire_identity_source"]["path"]),
        route_data["wire_identity_source"]["sha256"],
    )
    for rel in (
        "benchmark/task_benchmark.py",
        "plugins/tgs/layout/task_generate.py",
        "benchmark/tasks/llm_task.py",
    ):
        bind(CONFIG_ROOT / rel)
    cases = []
    for entry in entries:
        alias = entry["task_alias"]
        if suite == "small7" and alias not in SMALL.values():
            continue
        task = tasks[alias]
        benchmark = yaml.safe_load(
            bind(Path(task["config_path"]), task["config_sha256"]).read_text()
        )["benchmark"]
        if (
            benchmark["sub_task_name"] != task["official_sub_task_name"]
            or benchmark["task_name"] != task["task_definition_name"]
            or benchmark["platform"] != task["platform"]
        ):
            raise ValueError("YAML task identity changed")
        robot, ee = IDENTITIES[task["profile"]]
        if (
            router.select(
                dict(
                    task_name=task["official_sub_task_name"],
                    robot_type=robot,
                    ee_type=ee,
                )
            ).profile
            != task["profile"]
        ):
            raise ValueError("Ambiguous task/profile route")
        definition = json.loads(
            bind(
                CONFIG_ROOT
                / "benchmark/config/eval_tasks"
                / (benchmark["task_name"] + ".json")
            ).read_text()
        )
        variants = variant_count(definition.get("generalization", {}))
        instances = entry["instance_ids"] if suite == "full410" else [0]
        if entry["seed"] != 1 or entry["num_episode"] != 1:
            raise ValueError("Fixed seed1/one episode required")
        for instance in instances:
            if type(instance) is not int or instance < 0:
                raise ValueError("Nonnegative instance required")
            instructions = json.loads(
                bind(
                    CONFIG_ROOT
                    / "benchmark/config/llm_task"
                    / task["official_sub_task_name"]
                    / str(instance)
                    / "instructions.json"
                ).read_text()
            )["instructions"]
            details = variants * len(instructions)
            if details != entry["expected_details_per_case"]:
                raise ValueError(
                    "Catalog/detail count disagrees with official variants/instructions: "
                    + alias
                )
            coords = [
                dict(instance_id=instance, file_idx=f, episode_id=e)
                for f in range(variants)
                for e in range(len(instructions))
            ]
            cases.append(
                dict(
                    task,
                    case_id=f"{alias}__i{instance:03d}",
                    instance_ids=[instance],
                    seed=1,
                    num_episode=1,
                    expected_details=details,
                    expected_episode_coords=coords,
                )
            )
    if (len(cases), sum(c["expected_details"] for c in cases)) != expected:
        raise ValueError("Fixed suite case/detail totals changed")
    return dict(
        schema="xr0_evaluation_plan_v1",
        run_id=run_id,
        suite=suite,
        scope="fixed_suite_evaluation",
        main_commit=commit,
        routes_sha256=sha256(routes),
        catalog_sha256=sha256(catalog),
        source_files=sources,
        expected_cases=expected[0],
        expected_details=expected[1],
        execution="sequential_isolated_workers",
        cases=cases,
    )


class EvaluationScope:
    """An explicit fixed suite after independent static and seven-profile evidence."""

    def __init__(self, manifest, *, binding, router, weights):
        path = Path(manifest)
        self.record = r = json.loads(path.read_text())
        if (
            r.get("schema") != "xr0_fixed_evaluation_v1"
            or r.get("scope") != "fixed_suite_evaluation"
        ):
            raise ValueError("Explicit fixed evaluation manifest required")

        def bound_file(key):
            ref = r[key]
            file = (path.parent / ref["file"]).resolve()
            if (
                not file.is_relative_to(path.parent.resolve())
                or sha256(file) != ref["sha256"]
            ):
                raise ValueError("Evaluation bound file changed or escaped: " + key)
            return json.loads(file.read_text())

        plan, audit, coverage = (
            bound_file("plan"),
            bound_file("static_audit"),
            bound_file("coverage"),
        )
        exported = json.loads((Path(weights) / "inference_manifest.json").read_text())
        if (
            r["binding_sha256"] != sha256(binding)
            or r["routes_sha256"] != router.sha
            or r["weights_sha256"] != exported["weights"]["sha256"]
            or r["stats_sha256"] != exported["training_binding"]["stats_sha256"]
            or r["source_checkpoint"] != exported["source_checkpoint"]
            or r["source_global_step"] != exported["source_global_step"]
            or plan["routes_sha256"] != router.sha
            or plan["schema"] != "xr0_evaluation_plan_v1"
            or plan["run_id"] != r["run_id"]
            or audit["binding_sha256"] != r["binding_sha256"]
            or coverage["binding_sha256"] != r["binding_sha256"]
            or coverage["routes_sha256"] != router.sha
            or not coverage["passed"]
        ):
            raise ValueError(
                "Evaluation weight/statistics/plan/qualification identity changed"
            )
        counts = COUNTS[plan["suite"]]
        if (
            (len(plan["cases"]), sum(c["expected_details"] for c in plan["cases"]))
            != counts
            or r["case_ids"] != [c["case_id"] for c in plan["cases"]]
            or len(set(r["case_ids"])) != len(r["case_ids"])
        ):
            raise ValueError("Invalid fixed suite size")
        self.scopes = set()
        for c in plan["cases"]:
            profile = c["profile"]
            a = audit["profiles"][profile]
            if not all(
                a[k]
                for k in (
                    "arm_fk_passed",
                    "all_control_limits_passed",
                    "hash_in_candidate_allowlist",
                )
            ):
                raise ValueError("Evaluation requires static FK/order/limits")
            proof = coverage["profiles"][profile]
            proof_file = (path.parent / proof["file"]).resolve()
            if (
                not proof_file.is_relative_to(path.parent.resolve())
                or sha256(proof_file) != proof["sha256"]
            ):
                raise ValueError("Physical coverage evidence changed")
            result = json.loads(proof_file.read_text())
            if result.get("profile") != profile or not all(
                result.get(k) is True
                for k in (
                    "passed",
                    "terminal_ACK",
                    "worker_identity_main_asset_service_binding_verified",
                    "all_actions_finite_and_within_bound_physical_limits",
                    "native_recording_frame_counts_verified",
                )
            ):
                raise ValueError("Missing passing physical profile evidence")
            identity = dict(zip(("robot_type", "ee_type"), IDENTITIES[profile]))
            selected = router.select(
                dict(identity, task_name=c["official_sub_task_name"])
            )
            if selected.source != "official_task_name" or selected.profile != profile:
                raise ValueError("Evaluation task must use an exact frozen route")
            self.scopes.add((c["official_sub_task_name"], profile))
        self.profiles = tuple(dict.fromkeys(c["profile"] for c in plan["cases"]))
        self.router, self.sha = router, router.sha

    def select(self, params):
        selected = self.router.select(params)
        if (params.get("task_name"), selected.profile) not in self.scopes:
            raise ValueError("Request outside fixed evaluation suite")
        return selected

    def codec_profile(self, profile):
        if profile not in self.profiles:
            raise ValueError("Codec outside fixed evaluation suite")
        return profile
