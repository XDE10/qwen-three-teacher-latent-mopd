"""Convert a trusted legacy checkpoint into a separate weights-only checkpoint."""
import argparse
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch

from src.training import latent_mopd_three as trainer
from src.training import opd_v3
from src.training.runtime_v3 import read, validate_checkpoint, write


def _convert_engine(source, destination):
    reconstruct = np._core.multiarray._reconstruct
    # NumPy 1.x and 2.x serialized the same legacy uint32 RNG array under
    # different module paths. These globals are scoped to this explicit command.
    with torch.serialization.safe_globals([
        reconstruct, (reconstruct, 'numpy.core.multiarray._reconstruct'),
        np.ndarray, np.dtype, np.dtypes.UInt32DType,
    ]):
        legacy = torch.load(source, map_location='cpu', weights_only=True, mmap=True)
    if not isinstance(legacy, dict) or 'engine_state_schema' in legacy:
        raise ValueError('Expected a legacy checkpoint without an engine state schema')
    rng = opd_v3.pack_rng_state(*(legacy.pop(key) for key in ('python_rng', 'numpy_rng', 'torch_rng', 'cuda_rng')))
    torch.save({'engine_state_schema': opd_v3.ENGINE_STATE_SCHEMA, **legacy, **rng}, destination)


def migrate(source, destination):
    if source.is_symlink():
        raise ValueError('Source checkpoint must not be a symbolic link')
    source, destination = source.resolve(), destination.absolute()
    step = source.name.removeprefix('checkpoint-')
    if source.name != destination.name or not step.isdecimal() or source.name == step:
        raise ValueError('Source and destination must have the same checkpoint-<step> directory name')
    if destination.exists() or destination.is_symlink() or destination.resolve().is_relative_to(source):
        raise ValueError('Destination must be a new checkpoint directory outside the source')

    identity = read(source / 'run_identity.json')
    manifest = read(source / 'checkpoint_manifest.json')
    opd_checkpoint = isinstance(manifest, dict) and 'files' in manifest
    if opd_checkpoint:
        validate_checkpoint(source, identity)
    else:
        trainer.verify_checkpoint_files(source)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.checkpoint-migration-', dir=destination.parent) as staging:
        checkpoint = Path(staging) / source.name
        checkpoint.mkdir()
        for path in source.iterdir():
            if path.name in {'engine.pt', 'checkpoint_manifest.json'}:
                continue
            target = checkpoint / path.name
            if path.is_dir():
                shutil.copytree(path, target, symlinks=True)
            else:
                shutil.copy2(path, target, follow_symlinks=False)
        _convert_engine(source / 'engine.pt', checkpoint / 'engine.pt')
        if opd_checkpoint:
            files = manifest['files']
        else:
            files = manifest
        files['engine.pt'] = trainer.file_digest(checkpoint / 'engine.pt')
        write(checkpoint / 'checkpoint_manifest.json', manifest)
        if opd_checkpoint:
            opd_v3.restore_checkpoint(checkpoint, identity)
        else:
            trainer.restore_checkpoint(checkpoint, identity)
        checkpoint.rename(destination)
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--trust-legacy-source', action='store_true',
                        help='Confirm that the legacy checkpoint comes from a source you trust')
    args = parser.parse_args(argv)
    if not args.trust_legacy_source:
        parser.error('--trust-legacy-source is required')
    print(f'Migrated checkpoint: {migrate(args.source, args.destination)}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
