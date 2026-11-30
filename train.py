"""Train SUREGRN from scratch on the included SKNSH split."""
import argparse
from pathlib import Path

import torch

from suregrn.training import run


SKNSH_DEFAULTS = {
    'seed': 8888,
    'hidden_dim': 128,
    'heads': 4,
    'layers': 3,
    'dropout': 0.2,
    'learning_rate': 0.0003,
    'weight_decay': 0.001,
    'gradient_clip_norm': 5.0,
    'min_epochs': 1000,
    'max_epochs': 1500,
    'patience_epochs': 300,
    'validation_frequency': 5,
    'state_num_prototypes': 8,
    'state_embedding_dim': 32,
    'state_hidden_dim': 64,
    'state_nonlinear_dim': 8,
    'state_assignment_temperature': 1.0,
    'state_joint_alpha': 0.1,
    'state_joint_alpha_learnable': True,
    'gate_hidden_dim': 64,
    'tcr_q_max': 8,
    'tcr_budget_ratio': 0.25,
    'tcr_metric_rank': 12,
    'tcr_delta_hidden': 32,
    'tcr_beta_init': 0.01,
    'tcr_rank_rtol': 0.00001,
    'tcr_gap_rtol': 0.00001,
    'tcr_spectral_atol': 1e-10,
    'rank_r': 16,
    'spectral_bound': 1.5,
    'energy_kappa': 0.5,
    'coefficient_initial_value': 0.1,
    'solver_tolerance': 1e-8,
    'solver_max_iterations': 100,
    'solver_damping': 1.0,
}


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=root / 'data/SKNSH')
    parser.add_argument('--output', type=Path, default=root / 'runs/SKNSH')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--epochs', type=int, help='Override the epoch budget for a short execution check')
    parser.add_argument('--threads', type=int, default=4, help='Number of CPU operator threads')
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive')
    torch.set_num_threads(args.threads)
    config = SKNSH_DEFAULTS.copy()
    if args.epochs is not None:
        if args.epochs < 1:
            parser.error('--epochs must be positive')
        config['max_epochs'] = args.epochs
        config['min_epochs'] = min(config['min_epochs'], args.epochs)
    run(config, args.data, args.output, args.device)


if __name__ == '__main__':
    main()
