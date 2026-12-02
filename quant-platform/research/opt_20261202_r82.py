"""Run the frozen R82 experiment with restartable, bounded work units."""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

OUT = Path('reports/iter-v2/opt-20261202-r82')


def stage_numba_cache():
    destination = OUT/'numba-cache'
    for round_id in ('r80', 'r81'):
        source = OUT.parent/f'opt-20261202-{round_id}'/'numba-cache'
        for directory in source.iterdir():
            for path in directory.iterdir():
                target = destination/directory.name/path.name
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, target)


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=int, default=120)
    parser.add_argument('--deadline', type=float, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.deadline is not None:
        from research.opt_20261202_r82_experiment import run
        run(args.deadline)
        return 0
    if args.seconds < 10:
        parser.error('--seconds must be at least 10')
    OUT.mkdir(parents=True, exist_ok=True)
    lock = OUT/'run.lock'
    try:
        with lock.open('x', encoding='ascii') as stream:
            stream.write(str(os.getpid()))
    except FileExistsError:
        parser.error(f'R82 lock exists at {lock}')
    try:
        stage_numba_cache()
        env = {**os.environ, 'NUMBA_CACHE_DIR': str((OUT/'numba-cache').absolute()),
               'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'}
        deadline = started + args.seconds
        command = [sys.executable, '-B', '-m', 'research.opt_20261202_r82', '--deadline', str(deadline-2)]
        with subprocess.Popen(command, env=env) as worker:
            try:
                code = worker.wait(timeout=max(.01, deadline-time.monotonic()))
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()
                code = 0
                print('R82 time budget reached. Atomic checkpoints retained.', flush=True)
    finally:
        for path in OUT.rglob('*.tmp'):
            path.unlink()
        lock.unlink()
    print(f'R82 exit={code} elapsed={time.monotonic()-started:.2f}s', flush=True)
    return code


if __name__ == '__main__':
    sys.exit(main())
