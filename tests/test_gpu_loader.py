"""SDK discovery and import behavior without a GPU."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import deepquantum as dq
from deepquantum.custatevec.loader import load_gpu_executor, load_ixquantum_executor, resolve_backend, resolve_sdk


@pytest.mark.parametrize('layout', ['flat', 'lib', 'lib64'])
def test_resolve_sdk(tmp_path, monkeypatch, layout):
    include = tmp_path if layout == 'flat' else tmp_path / 'include'
    library = tmp_path if layout == 'flat' else tmp_path / layout
    include.mkdir(exist_ok=True)
    library.mkdir(exist_ok=True)
    (include / 'custatevec.h').touch()
    (library / 'libcustatevec.so.1.8.0').touch()
    monkeypatch.setenv('IXQUANTUM_ROOT', str(tmp_path))
    assert resolve_sdk('ixquantum') == (include, library / 'libcustatevec.so.1.8.0')


def test_missing_sdk(tmp_path, monkeypatch):
    monkeypatch.setenv('IXQUANTUM_ROOT', str(tmp_path))
    with pytest.raises(RuntimeError, match='IXQUANTUM_ROOT'):
        resolve_sdk('ixquantum')


@pytest.mark.parametrize('layout', ['lib', 'lib64'])
def test_nvidia_sdk_versioned_library(tmp_path, monkeypatch, layout):
    include = tmp_path / 'include'
    include.mkdir()
    library = tmp_path / layout
    library.mkdir()
    (include / 'custatevec.h').touch()
    target = library / 'libcustatevec.so.1'
    target.touch()
    monkeypatch.setenv('CUQUANTUM_ROOT', str(tmp_path))
    assert resolve_sdk('cuquantum') == (include, target)


def test_backend_selection(monkeypatch):
    monkeypatch.setattr(torch, 'corex', True, raising=False)
    assert resolve_backend() == 'ixquantum'
    with pytest.raises(RuntimeError, match='NVIDIA CUDA'):
        resolve_backend('cuquantum')
    monkeypatch.setattr(torch, 'corex', False)
    monkeypatch.setattr(torch.version, 'cuda', '12.6')
    assert resolve_backend() == 'cuquantum'
    with pytest.raises(RuntimeError, match='CoreX'):
        resolve_backend('ixquantum')
    monkeypatch.setattr(torch.version, 'cuda', None)
    with pytest.raises(RuntimeError, match='NVIDIA CUDA'):
        resolve_backend()
    with pytest.raises(ValueError, match='backend'):
        resolve_backend('unknown')


@pytest.mark.parametrize('backend', ['ixquantum', 'cuquantum'])
def test_backend_build_configuration(tmp_path, monkeypatch, backend):
    import torch.utils.cpp_extension as extension

    import deepquantum.custatevec.loader as loader

    monkeypatch.setattr(torch, 'corex', backend == 'ixquantum', raising=False)
    monkeypatch.setattr(torch.version, 'cuda', '12.6')
    monkeypatch.setattr(loader, 'resolve_sdk', lambda selected: (tmp_path, tmp_path / 'libcustatevec.so.1'))
    calls = []
    monkeypatch.setattr(extension, 'load', lambda **kwargs: calls.append(kwargs) or SimpleNamespace())
    load_gpu_executor(backend)
    assert calls[0]['name'] == f'deepquantum_gpu_executor_{backend}'
    assert [Path(p).name for p in calls[0]['sources']] == ['_gpu_executor.cpp', 'adjoint_kernels.cu']
    if backend == 'ixquantum':
        assert calls[0]['extra_cflags'] == ['-O3', '-std=c++17']
        assert calls[0]['extra_cuda_cflags'] == ['-O3', '-std=c++17', '-x', 'ivcore']
    else:
        assert calls[0]['extra_cflags'] == ['-O3']
        assert calls[0]['extra_cuda_cflags'] == ['-O3']
    assert calls[0]['extra_ldflags'][0] == str(tmp_path / 'libcustatevec.so.1')


def test_missing_nvidia_sdk_is_explicit(tmp_path, monkeypatch):
    monkeypatch.setenv('CUQUANTUM_ROOT', str(tmp_path))
    with pytest.raises(RuntimeError, match='CUQUANTUM_ROOT'):
        resolve_sdk('cuquantum')


def test_corex_optional(monkeypatch):
    monkeypatch.setattr(torch, 'corex', False, raising=False)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    importlib.reload(importlib.import_module('deepquantum.custatevec.loader'))
    circuit = dq.QubitCircuit(2)
    circuit.h(0)
    circuit.cnot(0, 1)
    state = circuit().reshape(-1)
    torch.testing.assert_close(state.abs().square(), torch.tensor([0.5, 0.0, 0.0, 0.5]))
    with pytest.raises(RuntimeError, match='available GPU|NVIDIA CUDA'):
        dq.custatevec.CircuitExecutor(circuit)
    with pytest.raises(RuntimeError, match='CoreX'):
        load_ixquantum_executor()


def test_distributed_executor_initializes_cuda_before_compile(monkeypatch):
    from deepquantum.custatevec import circuit

    calls = []

    def compile_distributed(module, plan, devices):
        calls.append('compile')
        return None, None

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 2)
    monkeypatch.setattr(torch.cuda, 'init', lambda: calls.append('init'))
    monkeypatch.setattr(circuit, 'resolve_backend', lambda backend: 'cuquantum')
    monkeypatch.setattr(circuit, 'load_gpu_executor', lambda *args, **kwargs: None)
    monkeypatch.setattr(circuit, 'compile_distributed', compile_distributed)

    dq.custatevec.CircuitExecutor(dq.QubitCircuit(2), devices=[0, 1])
    assert calls == ['init', 'compile']


def test_loader_reuses_extension_only_for_same_resolved_sdk(tmp_path, monkeypatch):
    import torch.utils.cpp_extension as extension

    from deepquantum.custatevec import loader

    monkeypatch.setattr(torch, 'corex', False, raising=False)
    monkeypatch.setattr(torch.version, 'cuda', '12.6')
    sdk = tmp_path / 'first'
    monkeypatch.setattr(loader, 'resolve_sdk', lambda backend: (sdk / 'include', sdk / 'libcustatevec.so'))
    calls = []

    def load(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace()

    monkeypatch.setattr(extension, 'load', load)
    first = loader.load_gpu_executor('auto')
    assert loader.load_gpu_executor('cuquantum') is first
    sdk = tmp_path / 'second'
    assert loader.load_gpu_executor('cuquantum') is not first
    assert len(calls) == 2
