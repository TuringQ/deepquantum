"""Build the shared cuStateVec executor for NVIDIA CUDA or Iluvatar CoreX."""

import os
import sys
from functools import cache
from pathlib import Path
from types import ModuleType


def resolve_backend(backend: str = 'auto') -> str:
    """Select the backend from the PyTorch build without falling back to a different SDK."""
    import torch

    if backend not in ('auto', 'cuquantum', 'ixquantum'):
        raise ValueError('backend must be auto, cuquantum, or ixquantum')
    corex = bool(getattr(torch, 'corex', False))
    selected = ('ixquantum' if corex else 'cuquantum') if backend == 'auto' else backend
    if selected == 'ixquantum' and not corex:
        raise RuntimeError('Install CoreX-enabled PyTorch to use the ixquantum backend')
    if selected == 'cuquantum' and (corex or not torch.version.cuda):
        raise RuntimeError('Install NVIDIA CUDA-enabled PyTorch to use the cuquantum backend')
    return selected


def resolve_sdk(backend: str) -> tuple[Path, Path]:
    """Return the cuStateVec include directory and shared library path.

    cuQuantum uses ``CUQUANTUM_ROOT`` or the installed cuStateVec wheel. ixquantum uses
    ``IXQUANTUM_ROOT`` (default ``/usr/local/corex``) with a flat or standard SDK layout.
    """
    if backend == 'cuquantum':
        roots = (
            [Path(os.environ['CUQUANTUM_ROOT']).expanduser()]
            if 'CUQUANTUM_ROOT' in os.environ
            else [Path(p) / sub for p in sys.path for sub in ('cuquantum', 'nvidia/custatevec')]
        )
        for root in roots:
            include = root / 'include'
            if not (include / 'custatevec.h').is_file():
                continue
            for directory in (root / 'lib', root / 'lib64'):
                for name in ('libcustatevec.so', 'libcustatevec.so.1'):
                    library = directory / name
                    if library.is_file():
                        return include.resolve(), library.resolve()
                libraries = sorted(directory.glob('libcustatevec.so.*'))
                if libraries:
                    return include.resolve(), libraries[0].resolve()
        raise RuntimeError(
            'cuQuantum SDK not found. Install custatevec-cu12 or set CUQUANTUM_ROOT (include/ and lib/).'
        )
    if backend != 'ixquantum':
        raise ValueError('SDK backend must be cuquantum or ixquantum')
    root = Path(os.environ.get('IXQUANTUM_ROOT', '/usr/local/corex')).expanduser()
    header = next((p for p in (root / 'include/custatevec.h', root / 'custatevec.h') if p.is_file()), None)
    library = next(
        (
            directory / 'libcustatevec.so.1.8.0'
            for directory in (root / 'lib64', root / 'lib', root)
            if (directory / 'libcustatevec.so.1.8.0').is_file()
        ),
        None,
    )
    if header is None or library is None:
        raise RuntimeError(
            f'ixquantum 1.8.0 SDK not found under {root}. Set IXQUANTUM_ROOT to a directory containing '
            'custatevec.h and libcustatevec.so.1.8.0, available from Iluvatar (天数).'
        )
    return header.resolve().parent, library.resolve()


def load_gpu_executor(backend: str = 'auto', *, double_precision: bool = False) -> ModuleType:
    """Build the native executor on first use and cache it by backend, precision and SDK paths."""
    backend = resolve_backend(backend)
    return _load_gpu_executor(backend, *resolve_sdk(backend), double_precision)


@cache
def _load_gpu_executor(backend: str, include: Path, library: Path, double_precision: bool) -> ModuleType:
    try:
        from torch.utils.cpp_extension import load
    except ImportError as exc:
        raise RuntimeError(f'Install the DeepQuantum build extra: pip install "deepquantum[{backend}]"') from exc
    source = Path(__file__).parent
    cflags = ['-O3', '-std=c++17'] if backend == 'ixquantum' else ['-O3']
    name = f'deepquantum_gpu_executor_{backend}'
    if double_precision:
        name += '_fp64'
        cflags.append('-DDQ_USE_FP64')
    try:
        return load(
            name=name,
            sources=[str(source / '_gpu_executor.cpp'), str(source / 'adjoint_kernels.cu')],
            extra_include_paths=[str(include)],
            extra_cflags=cflags,
            extra_cuda_cflags=cflags + (['-x', 'ivcore'] if backend == 'ixquantum' else []),
            extra_ldflags=[str(library), f'-Wl,-rpath,{library.parent}'],
            with_cuda=True,
            verbose=False,
        )
    except (OSError, RuntimeError) as exc:
        raise RuntimeError(
            f'Could not build/load the {backend} executor. Install deepquantum[{backend}], a compatible '
            'development toolkit (compiler, headers and runtime libraries), and matching PyTorch. '
            'See the original build error below.'
        ) from exc


def load_ixquantum_executor() -> ModuleType:
    """Load the ixquantum executor explicitly."""
    return load_gpu_executor('ixquantum')
