import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd


def run_cli(*arguments):
    environment = os.environ.copy()
    source = str(Path(__file__).resolve().parents[1] / 'src')
    environment['PYTHONPATH'] = source + os.pathsep + environment.get('PYTHONPATH', '')
    environment.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    return subprocess.run([sys.executable, '-B', '-m', 'dmpro.cli', *map(str, arguments)],
                           env=environment, text=True, capture_output=True)


def test_cli_local_train_impute_evaluate_pipeline(tmp_path):
    rng = np.random.default_rng(6)
    ids = [f'cg{i:08d}' for i in range(20)]
    samples = [f's{i}' for i in range(12)]
    source = pd.DataFrame(rng.random((8, 12)), index=ids[:8], columns=samples)
    target = pd.DataFrame(rng.random((16, 12)), index=ids[4:], columns=samples)
    annotation = pd.DataFrame({'ID': ids, 'chr': 22, 'pos': range(100, 120)})
    for name, frame in [('source', source), ('target', target)]:
        frame.to_csv(tmp_path / f'{name}.csv')
    annotation.to_csv(tmp_path / 'annotation.csv', index=False)
    trained = run_cli('train', '--source', tmp_path / 'source.csv',
        '--target', tmp_path / 'target.csv', '--annotation', tmp_path / 'annotation.csv',
        '--src-platform', 'HM450', '--tgt-platform', 'EPIC', '--out', tmp_path / 'model',
        '--epochs', '1', '--bin-size', '8', '--step-size', '8', '--encodings-size', '4',
        '--rank', '2', '--betas', '2', '--dtype', 'float32', '--device', 'cpu')
    assert trained.returncode == 0, trained.stderr
    prediction = tmp_path / 'prediction.csv'
    inferred = run_cli('impute', '--model', tmp_path / 'model',
        '--input', tmp_path / 'source.csv', '--out', prediction, '--output', 'all_target',
        '--chromosomes', '22', '--device', 'cpu')
    assert inferred.returncode == 0, inferred.stderr
    beta = pd.read_csv(prediction, index_col=0)
    assert set(beta.index) == set(target.index)
    assert beta.columns.tolist() == samples
    assert json.loads(Path(str(prediction) + '.report.json').read_text())['beta'] == 2
    evaluated = run_cli('evaluate', '--pred', prediction, '--truth', tmp_path / 'target.csv',
        '--annotation', tmp_path / 'annotation.csv', '--out', tmp_path / 'metrics.csv')
    assert evaluated.returncode == 0, evaluated.stderr
    metrics = pd.read_csv(tmp_path / 'metrics.csv')
    assert set(metrics['chr'].astype(str)) == {'all', '22'}
    assert len(metrics.loc[metrics['scope'].eq('sample')]) == 24


def test_cli_help_and_unknown_model_error_are_actionable(tmp_path):
    help_result = run_cli('--help')
    assert help_result.returncode == 0
    assert all(command in help_result.stdout for command in ('train', 'impute', 'evaluate'))
    from dmpro import __version__
    version = run_cli('--version')
    assert version.returncode == 0 and version.stdout.strip() == f'dmpro {__version__}'
    failed = run_cli('impute', '--model', tmp_path / 'missing',
                     '--input', tmp_path / 'missing.csv', '--out', tmp_path / 'out.csv')
    assert failed.returncode != 0
    assert 'error:' in failed.stderr and 'Traceback' not in failed.stderr


def test_cli_selects_ordered_samples_after_full_cohort_encoding(tmp_path):
    from bundles import model_bundle
    from dmpro import Imputer
    from dmpro.io import save_model
    bundle = model_bundle()
    save_model(bundle, tmp_path / 'model')
    ids = bundle.states[22].source_layout.probe_ids
    source = pd.DataFrame(np.random.default_rng(3).uniform(.1, .9, (8, 12)),
                          index=ids, columns=[f's{i}' for i in range(12)])
    source.to_csv(tmp_path / 'input.csv')
    (tmp_path / 'samples.txt').write_text('s8\ns1\ns5\n')
    inferred = run_cli('impute', '--model', tmp_path / 'model', '--input', tmp_path / 'input.csv',
        '--out', tmp_path / 'output.csv', '--device', 'cpu', '--samples', tmp_path / 'samples.txt')
    assert inferred.returncode == 0, inferred.stderr
    actual = pd.read_csv(tmp_path / 'output.csv', index_col=0)
    expected = Imputer.load(tmp_path / 'model', device='cpu').impute(source, samples=['s8', 's1', 's5'])
    pd.testing.assert_frame_equal(actual, expected.beta, check_dtype=False, rtol=1e-6)


def test_cli_registered_local_model_and_download(tmp_path, monkeypatch):
    from bundles import model_bundle
    from dmpro.io import save_model
    bundle = model_bundle()
    bundle.model_name = 'evo-hm450-epic'
    bundle.states[22].bases[2].fit_samples = tuple(f's{i}' for i in range(10))
    save_model(bundle, tmp_path / bundle.model_name)
    monkeypatch.setenv('DMPRO_MODEL_DIR', str(tmp_path))
    listing = run_cli('list-models')
    assert listing.returncode == 0, listing.stderr
    assert 'evo-hm450-epic' in listing.stdout and 'vhas-epicv1-epicv2' in listing.stdout
    downloaded = run_cli('download', '--model', bundle.model_name, '--chromosomes', '22')
    assert downloaded.returncode == 0, downloaded.stderr
    assert str(tmp_path / bundle.model_name) in downloaded.stdout
    source = pd.DataFrame(np.full((8, 10), .4), index=bundle.states[22].source_layout.probe_ids,
                          columns=[f's{i}' for i in range(10)])
    source.to_csv(tmp_path / 'source.csv')
    predicted = run_cli('impute', '--model', bundle.model_name, '--input', tmp_path / 'source.csv',
                        '--out', tmp_path / 'out.csv', '--chromosomes', '22', '--device', 'cpu')
    assert predicted.returncode == 0, predicted.stderr
    assert pd.read_csv(tmp_path / 'out.csv', index_col=0).shape == (12, 10)
