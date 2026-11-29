"""Train SUREGRN from scratch on the included SKNSH split."""
import argparse
import json
from pathlib import Path

import torch

from suregrn.training import run


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=root / 'configs/sknsh.json')
    parser.add_argument('--data', type=Path, default=root / 'data/SKNSH')
    parser.add_argument('--output', type=Path, default=root / 'runs/SKNSH')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--epochs', type=int, help='Override the epoch budget for a short execution check')
    parser.add_argument('--threads', type=int, default=4, help='Number of CPU operator threads')
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive')
    torch.set_num_threads(args.threads)
    config = json.loads(args.config.read_text(encoding='utf8'))
    if args.epochs is not None:
        if args.epochs < 1:
            parser.error('--epochs must be positive')
        config['max_epochs'] = args.epochs
        config['min_epochs'] = min(config['min_epochs'], args.epochs)
    run(config, args.data, args.output, args.device)


if __name__ == '__main__':
    main()
