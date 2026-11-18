"""Command-line adapters for local DMPro models."""

import argparse
from pathlib import Path

import pandas as pd

from . import __version__
from .evaluate import evaluate
from .imputer import Imputer
from .pretrained import download, list_models


def _matrix(path):
    path = Path(path)
    if path.suffix.lower() in ('.parquet', '.pq'):
        return pd.read_parquet(path)
    return pd.read_csv(path, index_col=0)


def _integers(value):
    return [int(part) for part in value.split(',')]


def _parser():
    parser = argparse.ArgumentParser(prog='dmpro', description='Local methylation imputation models')
    parser.add_argument('--version', action='version', version=f'%(prog)s {__version__}')
    commands = parser.add_subparsers(dest='command', required=True)
    train = commands.add_parser('train', help='Train a paired local model')
    for name in ('source', 'target', 'src-platform', 'tgt-platform', 'out'):
        train.add_argument('--' + name, required=True)
    train.add_argument('--annotation')
    train.add_argument('--source-annotation')
    train.add_argument('--target-annotation')
    train.add_argument('--bin-table')
    train.add_argument('--bin-size', type=int)
    train.add_argument('--step-size', type=int)
    train.add_argument('--epochs', type=int, default=300)
    train.add_argument('--lr', type=float, default=1e-3)
    train.add_argument('--batch-size', type=int, default=128)
    train.add_argument('--encodings-size', type=int, default=128)
    train.add_argument('--latent-norm', choices=('batch', 'feature', 'none'), default='batch')
    train.add_argument('--latent-act', choices=('sigmoid', 'softplus'), default='sigmoid')
    train.add_argument('--early-stopping', choices=('best_val', 'last'), default='best_val')
    train.add_argument('--patience', type=int)
    train.add_argument('--val-frac', type=float, default=.1)
    train.add_argument('--val-samples', help='Text file containing one validation sample per line')
    train.add_argument('--rank', type=int, default=400)
    train.add_argument('--betas', type=_integers, default=[2, 1])
    train.add_argument('--dtype', choices=('float16', 'float32'), default='float16')
    train.add_argument('--overwrite', action='store_true')
    impute = commands.add_parser('impute', help='Apply a local model directory')
    for name in ('model', 'input', 'out'):
        impute.add_argument('--' + name, required=True)
    impute.add_argument('--output', choices=('specific', 'all_target', 'merged'), default='specific')
    impute.add_argument('--beta', type=int, choices=(1, 2))
    impute.add_argument('--batch-size', type=int)
    impute.add_argument('--src-platform')
    impute.add_argument('--value', choices=('beta', 'M'), default='beta')
    impute.add_argument('--samples', help='Ordered prediction sample file; encode the full input cohort first')
    impute.add_argument('--cache-dir')
    commands.add_parser('list-models', help='List pretrained model families')
    fetch = commands.add_parser('download', help='Cache selected pretrained chromosomes')
    fetch.add_argument('--model', required=True)
    fetch.add_argument('--chromosomes', type=_integers)
    fetch.add_argument('--cache-dir')
    metrics = commands.add_parser('evaluate', help='Evaluate aligned prediction/truth values')
    metrics.add_argument('--pred', required=True)
    metrics.add_argument('--truth', required=True)
    metrics.add_argument('--annotation')
    metrics.add_argument('--train-mean')
    metrics.add_argument('--out')
    for command in (train, impute):
        command.add_argument('--device', default='auto')
        command.add_argument('--seed', type=int, default=0 if command is train else None)
        command.add_argument('--chromosomes', type=_integers)
    return parser


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == 'train':
            if bool(args.source_annotation) != bool(args.target_annotation):
                raise ValueError('Supply both source and target annotation files')
            if args.annotation and args.source_annotation:
                raise ValueError('Choose a shared annotation or separate platform annotations')
            annotation = pd.read_csv(args.annotation) if args.annotation else None
            if args.source_annotation:
                annotation = {'source': pd.read_csv(args.source_annotation),
                               'target': pd.read_csv(args.target_annotation)}
            validation = Path(args.val_samples).read_text().splitlines() if args.val_samples else None
            model = Imputer(args.src_platform, args.tgt_platform).fit(
                _matrix(args.source), _matrix(args.target), annotation=annotation,
                val_samples=validation, val_frac=args.val_frac, seed=args.seed,
                bin_table=pd.read_csv(args.bin_table) if args.bin_table else None,
                bin_size=args.bin_size, step_size=args.step_size, epochs=args.epochs,
                lr=args.lr, batch_size=args.batch_size, encodings_size=args.encodings_size,
                latent_norm=args.latent_norm, latent_act=args.latent_act,
                early_stopping=args.early_stopping, patience=args.patience,
                rank=args.rank, betas=args.betas, device=args.device, chromosomes=args.chromosomes)
            model.save(args.out, dtype=args.dtype, overwrite=args.overwrite)
        elif args.command == 'impute':
            model = (Imputer.load(args.model, device=args.device) if Path(args.model).is_dir()
                     else Imputer.from_pretrained(args.model, cache_dir=args.cache_dir, device=args.device))
            result = model.impute(_matrix(args.input), chromosomes=args.chromosomes,
                output=args.output, beta=args.beta, batch_size=args.batch_size,
                seed=args.seed, value=args.value, src_platform=args.src_platform,
                samples=Path(args.samples).read_text().splitlines() if args.samples else None)
            if Path(args.out).suffix.lower() in ('.parquet', '.pq'):
                result.to_parquet(args.out)
            else:
                result.to_csv(args.out)
        elif args.command == 'list-models':
            print(list_models().to_csv(index=False), end='')
        elif args.command == 'download':
            print(download(args.model, args.chromosomes, args.cache_dir))
        else:
            annotation = pd.read_csv(args.annotation) if args.annotation else None
            mean = pd.read_csv(args.train_mean, index_col=0).iloc[:, 0] if args.train_mean else None
            metrics = evaluate(_matrix(args.pred), _matrix(args.truth),
                               train_mean=mean, annotation=annotation)
            if args.out:
                metrics.to_csv(args.out, index=False)
            else:
                print(metrics.to_csv(index=False), end='')
    except (ValueError, OSError, ImportError, RuntimeError) as error:
        parser.error(str(error))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
