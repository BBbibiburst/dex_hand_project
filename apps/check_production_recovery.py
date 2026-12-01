"""Exercise coordinator owner-death recovery using an existing completed worker.

No new physics is allowed and copied source duration is never new production time.
"""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

from apps.five_task_production import load_config
from source.data.production_coordinator import pilot
from source.data.production_queue import ProductionQueue


def check(case, job_file, output, config_file):
    project = Path(__file__).resolve().parents[1]
    if not output.resolve().is_relative_to(project / 'outputs'):
        raise ValueError('Recovery diagnostics must stay in project outputs')
    if not json.loads((case / 'worker_result.json').read_text()).get('complete'):
        raise ValueError('A genuinely completed source worker is required')
    payload = json.loads(job_file.read_text())
    config = load_config(config_file)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'config.json').write_text(json.dumps(config, indent=2))
    job_id = 'owner_death_recovery_fixture'
    queue = ProductionQueue(output / 'inventory.sqlite')
    queue.enqueue(job_id, payload['task'], payload['asset_hash'], payload)
    shutil.copytree(case, output / 'work' / job_id / 'attempt_001')
    command = [sys.executable, '-c',
               'import os,sys; from pathlib import Path; '
               'from source.data.production_queue import ProductionQueue; '
               'q=ProductionQueue(Path(sys.argv[1])); assert q.claim() is not None; os._exit(42)',
               str(queue.path)]
    death = subprocess.run(command, timeout=10, check=False)
    if death.returncode != 42:
        raise RuntimeError('Fault child did not exit at the intended checkpoint')
    original = subprocess.Popen
    blocked_workers = []

    def forbid_new_physics(command, *args, **kwargs):
        if isinstance(command, (list, tuple)) and 'apps/production_worker.py' in command:
            blocked_workers.append(list(command))
            raise AssertionError('Recovery attempted to run physics again')
        return original(command, *args, **kwargs)

    with patch('source.data.production_coordinator.subprocess.Popen', forbid_new_physics):
        result = pilot(config, output, 1, 32000, resume=True)
    if blocked_workers or result['inventory']['episodes'] != 1 or result['results'][0]['state'] != 'EXPORTED':
        raise AssertionError('Completed worker recovery did not register exactly one copy')
    if list((output / 'work').rglob('job_002.json')):
        raise AssertionError('Recovery unexpectedly prepared another physical execution')
    report = {'passed': True, 'fault_child_exit': death.returncode,
              'source_case': str(case), 'source_job_file': str(job_file),
              'new_physics_worker_count': len(blocked_workers),
              'new_simulation_seconds': 0, 'new_formal_production_seconds': 0,
              'recovered_copies': 1, 'coordinator_result': result,
              'scope': 'Copied existing development source; not additional dataset coverage or production time'}
    (output / 'recovery_check.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', type=Path, required=True)
    parser.add_argument('--job-file', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=Path('configs/five_task_production.json'))
    args = parser.parse_args()
    print(json.dumps(check(args.case, args.job_file, args.output, args.config), indent=2))
