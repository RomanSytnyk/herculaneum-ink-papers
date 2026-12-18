"""Print the fine-tuning command or execute it with --run. Run from the repository root."""
import argparse
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ARMS = {
    'UF': ('PHerc0139', 'p3s4_mirror', 'p3s4_train_labels', 20261213, 'runs_p3s4'),
    'S9': ('PHerc0814', 'p9_ct', 'p9_labels', 20261219, 'runs_p9'),
    'S9b': ('PHerc0139', 'p9b_ct', 'p9b_labels', 20261219, 'runs_p9'),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=ARMS)
    parser.add_argument('--device', choices=['cpu', 'mps'], default='cpu')
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    scroll, volume, labels, seed, runs = ARMS[args.arm]
    output = Path(runs) / args.arm
    paths = ['external/villa_stos/pkg', f'data/{volume}.zarr', f'data/{labels}.parquet',
             'external/villa_stos/weights/stos-25.57m-linear-fs4.pt']
    cmd = [sys.executable, '-I', 'scripts/14_p3s4_train.py', paths[0], 'external/pyarrow',
           '--run', str(output), '--volume', paths[1], '--scroll', scroll, '--labels', paths[2]]
    if args.arm != 'UF':
        cmd += ['--tube-radius', '0']
    cmd += ['--init-from', paths[3], '--device', args.device, '--precision', 'float32',
            '--batch-size', '4', '--parts', '1', '--workers', '4', '--updates', '2500',
            '--seed', str(seed), '--learning-rate', '5e-5', '--final-learning-rate', '5e-6',
            '--warmup', '100', '--cooldown-from', '1250', '--cooldown-updates', '1250',
            '--checkpoint-every', '1250', '--log-every', '25']
    print(shlex.join(cmd), flush=True)
    if args.run:
        for path in paths:
            if not (ROOT / path).exists():
                parser.error(f'Missing {path}')
        if (ROOT / output).exists():
            parser.error(f'Run directory already exists: {output}')
        subprocess.run(cmd, check=True, cwd=ROOT)


if __name__ == '__main__':
    main()
