"""Direct variance shrinkage on additional D2 architectures and optional datasets."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import torch
import variance_study as variance
import ablate as ab
import run

PROJECT = run.PROJECT
D2 = run.D2


def reference(dataset, model, arm):
    group = 'baseline' if dataset in run.DATASETS else 'baseline-extended'
    return D2 / 'runs' / (group if arm == 'original' else 'm4-reviewed/adaptive') / dataset / model


def load_model(data, path, device, model):
    checkpoint = path / 'best.pt'
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    expected = run.contract(data, model, device, state['contract']['profile'] == 'smoke')
    for key in ('data', 'hparams', 'model', 'seed', 'window', 'batch_size', 'budget'):
        assert state['contract'][key] == expected[key], (key, path)
    if path.parent.name == data.name:
        assert json.loads((path / 'evaluation.json').read_text())['checkpoint_sha256'] == run.fingerprint(checkpoint)
    network = run.open_model(model, device, data)
    network.load_state_dict(state['model'])
    return network.eval(), run.fingerprint(checkpoint)


def execute(dataset, model, device, root, smoke):
    data = run.load_data(PROJECT / 'data', dataset)
    assert data.observed is None, 'This training path requires complete source observations'
    path = root / dataset / model / ('smoke' if smoke else 'full')
    configuration = dict(run.contract(data, model, device, smoke), arm='adaptive', estimator='direct')
    for source in ('variance_extended.py', 'variance_study.py', 'ablate.py', 'interventions.py', 'training_arms.py'):
        configuration['code']['D2/' + source] = run.fingerprint(D2 / source)
    def ref(ds, arm):
        return reference(ds, model, arm)
    def load(data, folder, device):
        return load_model(data, folder, device, model)
    with patch.object(ab, 'stats', variance.direct), patch.object(ab, 'refpath', ref), patch.object(ab, 'load', load), patch.object(ab.training_arms, 'adaptive_predict', ab.partial(ab.training_predict, mode='direct')):
        run.train(data, model, device, path, configuration)
        models = {arm: load(data, ref(dataset, arm), device) for arm in ('original', 'adaptive')}
        models['historical'] = models['adaptive']
        models['direct'] = load(data, path, device)
        ab.evaluate(data, models, device, path, smoke)
    scores = pd.read_csv(path / 'scores.csv')
    assert len(scores) == 156 and scores[['mae', 'rmse']].notna().all().all()
    rows = scores.query("subset == 'all'").copy()
    rows.loc[(rows.scenario == 'outage') & (rows.severity == 48), 'scenario'] = 'outage48'
    summary = rows.groupby(['dataset', 'scenario', 'mode'])[['mae', 'rmse']].mean().unstack('mode')
    for metric in ('mae', 'rmse'):
        summary[(metric, 'change_pct')] = 100 * (summary[(metric, 'direct')] / summary[(metric, 'adaptive')] - 1)
    summary.columns = [f'{metric}_{arm}' for metric, arm in summary.columns]
    summary.reset_index().assign(model=model).to_csv(path / 'summary.csv', index=False)
    print(dataset, model, 'complete', flush=True)
    return pd.read_csv(path / 'summary.csv')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=('mps', 'cpu'), default='mps')
    parser.add_argument('--dataset', action='append', choices=('ETTh1', 'ETTh2', 'Electricity'))
    parser.add_argument('--model', action='append', choices=run.MODELS)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.device == 'mps' and not torch.backends.mps.is_available():
        parser.error('MPS unavailable')
    variance.check()
    torch.set_num_threads(2)
    datasets = args.dataset or ['ETTh1', 'ETTh2']
    models = args.model or ['iTransformer', 'Autoformer', 'Informer']
    root = PROJECT / ('variance-extended-' + args.device)
    with run.run_lock(root):
        results = [execute(dataset, model, torch.device(args.device), root, args.smoke) for dataset in datasets for model in models]
        pd.concat(results).to_csv(root / ('smoke-summary.csv' if args.smoke else 'summary.csv'), index=False)


if __name__ == '__main__':
    main()
