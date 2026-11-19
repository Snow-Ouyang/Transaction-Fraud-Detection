"""Resume frozen search after WinError5 on concurrent output-directory creation.

Precreate/probe directories sequentially. Reuse every verified completed fold.
"""
from pathlib import Path
import argparse
import importlib.util
import os
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location('lightweight_frozen_engine', HERE/'run_lightweight.py')
engine = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = engine
SPEC.loader.exec_module(engine)


def prepare_recovery():
    engine.prepare()
    engine.initialize()
    p = engine.read(HERE/'protocol.json')
    completed = []
    for job in p['jobs']:
        for k in range(6):
            folder = HERE/'runs'/job['run_id']/f'block{k}'
            assert folder.resolve().is_relative_to(HERE.resolve())
            for attempt in range(4):
                try:
                    folder.mkdir(parents=True, exist_ok=True)
                    probe = folder/'.directory_write_probe'
                    probe.write_text('directory access only; no model changes', encoding='utf-8')
                    probe.unlink()
                    break
                except PermissionError:
                    if attempt == 3:
                        raise
                    time.sleep(.5)
            if (folder/'result.json').exists():
                engine.engine.validate_fold(job, k)
                files = ['result.json', 'scores.npz', 'schema.json', 'native_parameters.json']
                completed.append(dict(run_id=job['run_id'], fold=k,
                    hashes={str(folder/name): engine.sha256(folder/name) for name in files}))
    if (HERE/'qa/directory_recovery.json').exists():
        for row in engine.read(HERE/'qa/directory_recovery.json')['completed_folds_retained']:
            for path, h in row['hashes'].items():
                assert engine.sha256(Path(path)) == h
    else:
        engine.write_json(HERE/'qa/directory_recovery.json', dict(created_utc=engine.stamp(),
            reason='WinError5 during child mkdir; precise source of denial unproven. Sequential precreation/write probes avoid concurrent parent creation.',
            all48_output_directories_write_probed=True, completed_folds_retained=completed,
            remaining_fits=48-len(completed), original_failure_sha256=engine.sha256(HERE/'failure.json'),
            frozen_runner_sha256=engine.sha256(HERE/'run_lightweight.py'),
            frozen_protocol_sha256=engine.sha256(HERE/'protocol.json'), recovery_script_sha256=engine.sha256(Path(__file__)),
            model_parameters_features_and_algorithms_unchanged=True))
    print('RECOVERY_PREFLIGHT', len(completed), 'completed folds verified; remaining', 48-len(completed), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.prepare_only:
        prepare_recovery()
        return
    lock = HERE/'pipeline.lock'
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, str(os.getpid()).encode()); os.close(fd)
    try:
        prepare_recovery()
        engine.run()
        engine.finish()
    except Exception:
        engine.write_json(HERE/'recovery_failure.json', dict(time_utc=engine.stamp(),
            traceback=traceback.format_exc(), completed_folds_preserved=True))
        engine.progress('recovery failed; see recovery_failure.json')
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
