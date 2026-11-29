"""Train on the fixed split and select a checkpoint by validation AP."""
import csv
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score

from .data import SKNSHData
from .model import SUREGRN


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf8')


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def score_split(data, pairs, labels, logits):
    y = labels.detach().cpu().numpy().astype(np.int64)
    z = logits.detach().cpu().numpy().astype(np.float64)
    if not np.isfinite(z).all() or np.unique(y).size != 2:
        raise ValueError('Evaluation requires finite scores and both label classes')
    p = expit(z)
    source = pairs[0].detach().cpu().numpy()
    per_tf = []
    for index in sorted(data.assayed_indices):
        keep = source == index
        target_y, target_p = y[keep], p[keep]
        defined = np.unique(target_y).size == 2
        per_tf.append({
            'tf': data.names[index], 'candidates': int(keep.sum()),
            'positive': int(target_y.sum()),
            'auprc': float(average_precision_score(target_y, target_p)) if defined else None,
            'auroc': float(roc_auc_score(target_y, target_p)) if defined else None,
        })
    macro = [row['auprc'] for row in per_tf if row['auprc'] is not None]
    metrics = {
        'auprc': float(average_precision_score(y, p)),
        'auroc': float(roc_auc_score(y, p)),
        'tf_macro_ap': float(np.mean(macro)) if macro else None,
        'candidates': int(y.size), 'positive': int(y.sum()), 'defined_tfs': len(macro),
    }
    return metrics, per_tf


def run(config, data_dir, output_dir, device):
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Choose an empty output directory: ' + str(output))
    device = torch.device(device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is not available; use --device cpu')
    if config['max_epochs'] < 1 or config['validation_frequency'] < 1:
        raise ValueError('Epoch and validation intervals must be positive')
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / 'config.json', config)
    save_json(output / 'status.json', {'status': 'running'})
    try:
        seed_all(config['seed'])
        data = SKNSHData(data_dir, device=device)
        model = SUREGRN(data, config).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay']
        )
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        best_ap, best_epoch, best_validation = float('-inf'), 0, None
        best_path = output / 'best.pt'
        started = time.perf_counter()
        with (output / 'history.jsonl').open('w', encoding='utf8') as history:
            for epoch in range(1, config['max_epochs'] + 1):
                model.train()
                optimizer.zero_grad(set_to_none=True)
                loss, diagnostics = model.training_loss(data)
                if not torch.isfinite(loss):
                    raise RuntimeError('Non-finite training loss')
                loss.backward()
                gradient = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), config['gradient_clip_norm'], error_if_nonfinite=True
                )
                optimizer.step()
                synchronize(device)
                row = {'epoch': epoch, 'loss': float(loss.detach()), 'gradient_norm': float(gradient),
                       **{key: float(value) for key, value in diagnostics.items()}}
                if row['certificate'] > config['spectral_bound'] + 1e-8:
                    raise RuntimeError('The kernel spectral certificate exceeded its bound')
                if row['residual'] > config['solver_tolerance']:
                    raise RuntimeError('Implicit inference failed to converge')
                validate = epoch % config['validation_frequency'] == 0 or epoch == config['max_epochs']
                if validate:
                    model.eval()
                    with torch.no_grad():
                        logits = model(data)
                    pairs, labels = data.splits['validation']
                    validation, _ = score_split(data, pairs, labels, logits[data.split_ids['validation']])
                    row.update({'validation_' + key: value for key, value in validation.items()})
                    if validation['auprc'] > best_ap:
                        best_ap, best_epoch, best_validation = validation['auprc'], epoch, validation
                        checkpoint = {
                            'model_state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                            'config': config, 'epoch': epoch, 'validation': validation,
                            'validation_logits': logits[data.split_ids['validation']].cpu(),
                            'data_manifest_sha256': data.manifest_sha256,
                        }
                        temporary = output / 'best.pt.tmp'
                        torch.save(checkpoint, temporary)
                        os.replace(temporary, best_path)
                    row.update({'best_epoch': best_epoch, 'best_validation_ap': best_ap})
                    print(json.dumps(row, allow_nan=False), flush=True)
                history.write(json.dumps(row, allow_nan=False) + '\n')
                history.flush()
                if epoch >= config['min_epochs'] and best_epoch and epoch - best_epoch >= config['patience_epochs']:
                    break
        synchronize(device)
        training_seconds = time.perf_counter() - started
        checkpoint = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        model.eval()
        inference_start = time.perf_counter()
        with torch.no_grad():
            logits, diagnostics, _ = model.field(data)
        synchronize(device)
        inference_seconds = time.perf_counter() - inference_start
        validation_logits = logits[data.split_ids['validation']]
        error = float((validation_logits - checkpoint['validation_logits']).abs().max())
        if error >= 2e-4:
            raise RuntimeError('Restored checkpoint did not reproduce validation logits')
        save_json(output / 'selection.json', {
            'criterion': 'validation_average_precision', 'best_epoch': best_epoch,
            'validation': best_validation, 'validation_replay_max_error': error,
            'test_labels_loaded_before_selection': False,
        })
        # Test labels become available only after checkpoint selection and restoration.
        test_pairs, test_labels = data.load_test_split()
        all_splits = dict(data.splits, test=(test_pairs, test_labels))
        result, grouped = {}, []
        for split, (pairs, labels) in all_splits.items():
            selected_logits = logits[data.ids(pairs)]
            result[split], rows = score_split(data, pairs, labels, selected_logits)
            grouped.extend(dict(split=split, **row) for row in rows)
            np.savez_compressed(
                output / (split + '_predictions.npz'), edge_index=pairs.cpu().numpy(),
                labels=labels.cpu().numpy(), logits=selected_logits.cpu().numpy(),
                probabilities=selected_logits.sigmoid().cpu().numpy(),
            )
        with (output / 'metrics.csv').open('w', newline='', encoding='utf8') as stream:
            writer = csv.DictWriter(stream, fieldnames=['split'] + list(result['test']))
            writer.writeheader()
            writer.writerows(dict(split=key, **value) for key, value in result.items())
        with (output / 'per_tf_metrics.csv').open('w', newline='', encoding='utf8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(grouped[0]))
            writer.writeheader()
            writer.writerows(grouped)
        summary = {
            'dataset': 'SKNSH', 'seed': config['seed'], 'best_epoch': best_epoch,
            'stopped_epoch': epoch, 'metrics': result, 'training_seconds': training_seconds,
            'inference_seconds': inference_seconds,
            'parameters': sum(p.numel() for p in model.parameters()),
            'device': str(device),
            'peak_gpu_allocated_mb': torch.cuda.max_memory_allocated(device) / 2**20 if device.type == 'cuda' else None,
            'data_manifest_sha256': data.manifest_sha256,
            'torch_version': torch.__version__,
            'solver': {key: float(value) for key, value in diagnostics.items()},
        }
        save_json(output / 'summary.json', summary)
        save_json(output / 'status.json', {'status': 'completed'})
        print(json.dumps({'validation': result['validation'], 'test': result['test']}, indent=2), flush=True)
        return summary
    except BaseException as exc:
        save_json(output / 'status.json', {'status': 'failed', 'error': str(exc)})
        raise
