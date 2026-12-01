"""Package existing P32 evidence into a development inventory; no simulation."""

import argparse
import json
from pathlib import Path
import sys
import time
import traceback

from source.data.five_task_dataset import sha256_file
from source.data.production_artifacts import isolate_duplicate, package_episode, reconcile_episode, register_artifact
from source.data.production_queue import ProductionQueue


def run(case, root, job_id, fault=None):
    project = Path(__file__).resolve().parent.parent
    if not root.resolve().is_relative_to(project / "outputs"):
        raise ValueError("Development packaging is restricted to project outputs")
    manifest = case / "source_episode/manifest.json"
    source = json.loads(manifest.read_text())
    result = json.loads((case / "result.json").read_text())
    registry = json.loads((project / "outputs/five_task_p31/object_registry.json").read_text())
    identities = {row["object_id"]: row["asset_hash"] for row in registry["objects"]}
    identity = source["object_id"]
    if identity.startswith("procedural_bolt:"):
        identity = "procedural_bolt_family"
    asset = identities[identity]
    queue = ProductionQueue(root / "inventory.sqlite")
    payload = {"case": str(case.resolve()), "manifest_sha256": sha256_file(manifest)}
    queue.enqueue(job_id, result["task"], asset, payload)
    recovered = queue.recover(abandoned=True)
    with queue.connect() as db:
        state = db.execute("SELECT state FROM jobs WHERE job_id=?", (job_id,)).fetchone()["state"]
    if state in ("EXPORTED", "DUPLICATE"):
        if state == "DUPLICATE":
            isolate_duplicate(root, job_id)
        if reconcile_episode(root, job_id)["state"] != "READY_TO_REGISTER":
            raise ValueError("Registered job has missing files")
        return {"state": state, "already_completed": True, "inventory": queue.status()}
    job = queue.claim([result["task"]], lease_seconds=300)
    if job is None:
        raise RuntimeError("No claimable job; an existing live lease or quarantine requires inspection")
    existing = reconcile_episode(root, job["job_id"])
    if existing["state"] == "NO_ARTIFACT":
        actual_case = Path(job["payload"]["case"])
        if sha256_file(actual_case / "source_episode/manifest.json") != job["payload"]["manifest_sha256"]:
            raise ValueError("Source manifest changed after job creation")
        package_episode(actual_case, root, job["job_id"], job["asset_hash"],
                        fault=fault, job_payload=job["payload"])
    state = register_artifact(queue, job, root, allow_development=True)
    return {"state": state, "recovered_jobs": recovered, "inventory": queue.status(),
            "production_data": False, "note": "Existing development evidence; not new simulation hours"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--inject-fault", choices=("before_rename", "after_rename"))
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.case, args.root, args.job_id, args.inject_fault), indent=2))
    except Exception:
        if args.root.resolve().is_relative_to(Path(__file__).resolve().parent.parent / "outputs"):
            logs = args.root / "failures"
            logs.mkdir(parents=True, exist_ok=True)
            with (logs / f"{time.time_ns()}.json").open("x") as stream:
                json.dump({"argv": sys.argv, "traceback": traceback.format_exc()}, stream, indent=2)
        raise
