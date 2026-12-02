#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from cfv1_pipeline_common import atomic_json, load_json


def sbatch(args: list[str]) -> str:
    out = subprocess.check_output(["sbatch", "--parsable", *args], text=True).strip()
    return out.split(";")[0]


def artifact_reusable(path: Path, semantic_hash: str) -> bool:
    if not path.is_file():
        return False
    try:
        m = load_json(path)
    except Exception:
        return False
    return (
        m.get("status") == "PASS"
        and m.get("semantic_hash") == semantic_hash
        and m.get("technical_smoke") is False
    )


def latest_smoke_pass(ws: Path) -> Path | None:
    roots = sorted(
        (ws / "outputs" / "phase1_mechanism_smoke_v1").glob("job_*/SMOKE_AUDIT.json"),
        key=lambda p: p.stat().st_mtime if p.exists() else 0,
        reverse=True,
    )
    for p in roots:
        try:
            if load_json(p).get("status") == "PASS":
                return p
        except Exception:
            pass
    return None


def write_map(path: Path, targets: list[str]):
    atomic_json(path, {"targets": targets, "n": len(targets)})


def dep_arg(ids: list[str]) -> list[str]:
    ids = [x for x in ids if x]
    return [] if not ids else ["--dependency=afterok:" + ":".join(ids)]


def split_host_expr(expr: str) -> list[str]:
    """Split comma-separated Slurm host expressions, respecting [] groups."""
    parts, cur, depth = [], [], 0
    for ch in expr:
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth < 0:
                raise RuntimeError(f"Malformed host expression: {expr}")
        if ch == "," and depth == 0:
            token = "".join(cur).strip()
            if token:
                parts.append(token)
            cur = []
        else:
            cur.append(ch)
    if depth != 0:
        raise RuntimeError(f"Malformed host expression: {expr}")
    token = "".join(cur).strip()
    if token:
        parts.append(token)
    return parts


def expand_host_expr(expr: str) -> set[str]:
    hosts: set[str] = set()
    for token in split_host_expr(expr):
        out = subprocess.check_output(
            ["scontrol", "show", "hostnames", token],
            text=True,
            stderr=subprocess.STDOUT,
        )
        hosts.update(x.strip() for x in out.splitlines() if x.strip())
    if not hosts:
        raise RuntimeError(f"Host expression expanded to empty set: {expr}")
    return hosts


def partition_nodes(partition: str) -> set[str]:
    out = subprocess.check_output(
        ["sinfo", "-h", "-p", partition, "-N", "-o", "%N"],
        text=True,
        stderr=subprocess.STDOUT,
    )
    nodes = {x.strip() for x in out.splitlines() if x.strip()}
    if not nodes:
        raise RuntimeError(f"No nodes found for partition {partition}")
    return nodes


def routing_args(partition: str, candidate_expr: str) -> tuple[list[str], dict]:
    """
    Treat *_nodelist in the resource profile as an ELIGIBLE HOST SET, not as
    Slurm --nodelist.  We request exactly one node and exclude all partition
    nodes outside that eligible set. This gives OR semantics across H200/A100.
    """
    pool = partition_nodes(partition)
    candidates = expand_host_expr(candidate_expr)
    eligible = sorted(pool & candidates)
    if not eligible:
        raise RuntimeError(
            f"No eligible nodes: partition={partition}, candidates={sorted(candidates)}, "
            f"partition_nodes={sorted(pool)}"
        )
    excluded = sorted(pool - candidates)
    args = ["--nodes=1"]
    if excluded:
        args += ["--exclude", ",".join(excluded)]
    meta = {
        "partition": partition,
        "candidate_expression": candidate_expr,
        "eligible_nodes_in_partition": eligible,
        "excluded_nodes": excluded,
        "routing_semantics": "single_node_with_exclusion_based_candidate_OR",
    }
    return args, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--allow-without-smoke", action="store_true")
    ap.add_argument(
        "--resolve-only",
        action="store_true",
        help="Resolve scheduler routing without submitting jobs.",
    )
    args = ap.parse_args()

    ws = Path(args.workspace).resolve()
    reg = load_json(ws / "registry" / "phase1_mechanism_pipeline_registry_v1.json")
    profile = load_json(ws / "protocol" / "resource_profile_shared_v1.json")
    partition = profile["partition"]

    route_small, meta_small = routing_args(partition, profile["small_model_nodelist"])
    route_large, meta_large = routing_args(partition, profile["large_model_nodelist"])
    route_basis, meta_basis = routing_args(partition, profile["basis_nodelist"])
    routing = {"small": meta_small, "large": meta_large, "basis": meta_basis}

    if args.resolve_only:
        print("PHASE1_SCHEDULER_ROUTING_RESOLVE_PASS=true")
        print(json.dumps(routing, indent=2))
        return

    smoke = latest_smoke_pass(ws)
    if smoke is None and not args.allow_without_smoke:
        raise RuntimeError("No PASS full-chain smoke found; refusing full Phase-1 submission")

    stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}"
    run = ws / "manifests" / "phase1_pipeline_runs" / stamp
    run.mkdir(parents=True, exist_ok=False)

    coll_missing = []
    for t in reg["collection_targets"]:
        p = ws / "outputs" / "phase1_mechanism_v1" / "collection" / t["target_id"] / "manifest.json"
        if not artifact_reusable(p, t["semantic_hash"]):
            coll_missing.append(t)

    basis_missing = []
    for t in reg["basis_targets"]:
        p = ws / "outputs" / "phase1_mechanism_v1" / "basis" / t["target_id"] / "manifest.json"
        if not artifact_reusable(p, t["semantic_hash"]):
            basis_missing.append(t)

    causal_missing = []
    for t in reg["causal_targets"]:
        p = (
            ws
            / "outputs"
            / "phase1_mechanism_v1"
            / "causal"
            / t["condition_id"]
            / f"layer_{t['layer']}"
            / "manifest.json"
        )
        if not artifact_reusable(p, t["semantic_hash"]):
            causal_missing.append(t)

    jobs: dict[str, str] = {}
    try:
        coll_jobs = []
        for cls, conc, route in (
            ("small", int(profile["small_array_parallelism"]), route_small),
            ("large", int(profile["large_array_parallelism"]), route_large),
        ):
            tids = [t["target_id"] for t in coll_missing if t["resource_class"] == cls]
            if tids:
                mp = run / f"collection_{cls}.json"
                write_map(mp, tids)
                batch_size = 4 if cls == "large" else 8
                jid = sbatch([
                    "--job-name", f"pfq_cfv1p1col_{cls}",
                    "-p", partition,
                    *route,
                    "--array", f"0-{len(tids)-1}%{conc}",
                    "--export", f"ALL,WS={ws},TARGET_MAP={mp},BATCH_SIZE={batch_size}",
                    str(ws / "slurm" / "phase1_collection_worker.sbatch"),
                ])
                jobs[f"collection_{cls}"] = jid
                coll_jobs.append(jid)

        basis_jobs = []
        btids = [t["target_id"] for t in basis_missing]
        if btids:
            mp = run / "basis.json"
            write_map(mp, btids)
            jid = sbatch([
                *dep_arg(coll_jobs),
                "--job-name", "pfq_cfv1p1basis",
                "-p", partition,
                *route_basis,
                "--array", f"0-{len(btids)-1}%{int(profile['basis_array_parallelism'])}",
                "--export", f"ALL,WS={ws},TARGET_MAP={mp}",
                str(ws / "slurm" / "phase1_basis_worker.sbatch"),
            ])
            jobs["basis"] = jid
            basis_jobs = [jid]

        upstream = basis_jobs or coll_jobs
        causal_jobs = []
        for cls, conc, route in (
            ("small", int(profile["small_array_parallelism"]), route_small),
            ("large", int(profile["large_array_parallelism"]), route_large),
        ):
            tids = [t["target_id"] for t in causal_missing if t["resource_class"] == cls]
            if tids:
                mp = run / f"causal_{cls}.json"
                write_map(mp, tids)
                row_batch = 1 if cls == "large" else 2
                jid = sbatch([
                    *dep_arg(upstream),
                    "--job-name", f"pfq_cfv1p1causal_{cls}",
                    "-p", partition,
                    *route,
                    "--array", f"0-{len(tids)-1}%{conc}",
                    "--export", f"ALL,WS={ws},TARGET_MAP={mp},ROW_BATCH={row_batch},METHOD_BATCH=8",
                    str(ws / "slurm" / "phase1_causal_worker.sbatch"),
                ])
                jobs[f"causal_{cls}"] = jid
                causal_jobs.append(jid)

        upstream2 = causal_jobs or upstream
        agg = sbatch([
            *dep_arg(upstream2),
            "--export", f"ALL,WS={ws}",
            str(ws / "slurm" / "phase1_aggregate.sbatch"),
        ])
        jobs["aggregate"] = agg

        aud = sbatch([
            "--dependency=afterok:" + agg,
            "--export", f"ALL,WS={ws}",
            str(ws / "slurm" / "phase1_audit.sbatch"),
        ])
        jobs["audit"] = aud

    except Exception as e:
        atomic_json(
            run / "submission_failed.json",
            {
                "status": "SUBMISSION_FAILED",
                "run_id": stamp,
                "error": repr(e),
                "jobs_submitted_before_failure": jobs,
                "routing": routing,
            },
        )
        raise

    plan = {
        "status": "SUBMITTED",
        "run_id": stamp,
        "smoke_audit": str(smoke) if smoke else None,
        "resource_profile": profile,
        "scheduler_routing": routing,
        "cache": {
            "collection_total": 15,
            "collection_reused": 15 - len(coll_missing),
            "collection_new": len(coll_missing),
            "basis_total": 15,
            "basis_reused": 15 - len(basis_missing),
            "basis_new": len(basis_missing),
            "causal_total": 30,
            "causal_reused": 30 - len(causal_missing),
            "causal_new": len(causal_missing),
        },
        "jobs": jobs,
        "final_audit_job": aud,
    }
    atomic_json(run / "submission_plan.json", plan)
    atomic_json(ws / "manifests" / "phase1_pipeline_latest_submission.json", plan)
    print("PHASE1_FULL_PIPELINE_SUBMITTED=true")
    print(json.dumps(plan, indent=2))
    print("FINAL_AUDIT_JOB=", aud)


if __name__ == "__main__":
    main()
