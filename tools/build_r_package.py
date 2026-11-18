#!/usr/bin/env python3
"""Build DMPro with the authoritative Python sources bundled for basilisk."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--r', default='R', help='R executable')
    parser.add_argument('--output', type=Path, default=Path('dist'))
    parser.add_argument('--no-vignettes', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='dmpro-r-build-') as temporary:
        source = Path(temporary) / 'DMPro'
        shutil.copytree(root / 'r/DMPro', source)
        vendor = source / 'inst/python'
        vendor.mkdir(parents=True, exist_ok=True)
        for name in ('pyproject.toml', 'README.md'):
            shutil.copy2(root / 'python' / name, vendor / name)
        shutil.copytree(root / 'python/src/dmpro', vendor / 'src/dmpro',
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        hashes = {str(path.relative_to(vendor)): hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in sorted(vendor.rglob('*')) if path.is_file()}
        (source / 'inst/python-source.json').write_text(json.dumps(hashes, indent=2) + '\n')
        command = [args.r, 'CMD', 'build', '--no-manual']
        if args.no_vignettes:
            command.append('--no-build-vignettes')
        subprocess.run(command + [str(source)], cwd=output, check=True)


if __name__ == '__main__':
    main()
