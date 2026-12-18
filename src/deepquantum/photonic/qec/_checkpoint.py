"""Checks performed before PyTorch copies a prepared optical state into another module."""

import warnings

import torch
from torch import nn

from ..state import BargmannState


def check_buffers(module: nn.Module, state_dict: dict, prefix: str, assign: bool, finite: bool = False) -> None:
    """Check incoming shapes and comb precision before changing calibration or buffers."""
    for name, target in module.named_buffers(recurse=False):
        value = state_dict.get(prefix + name)
        if value is None:
            continue
        if value.shape != target.shape:
            raise RuntimeError(f'size mismatch for {prefix}{name}: expected {target.shape}, got {value.shape}')
        if finite and not assign and isinstance(module, BargmannState) and name == 'coeff_c':
            module._check_comb_precision(value, target.real.dtype)


def prepare_buffers(module: nn.Module, state_dict: dict, prefix: str, assign: bool) -> None:
    """Restore a physical snapshot without retaining the receiving preparation graph."""
    if not assign:
        for name, tensor in module.named_buffers(recurse=False):
            if prefix + name not in state_dict:
                continue
            # Computed buffers belong to the old source parameters. A broadcast
            # covariance also needs independent writable storage before copy_.
            if tensor.grad_fn is not None or 0 in tensor.stride() or tensor.is_inference():
                if tensor.grad_fn is not None:
                    warnings.warn(
                        'Restoring fixed optical buffers. Rebuild the source from its parameters for training.',
                        stacklevel=4,
                    )
                setattr(module, name, tensor.detach().clone(memory_format=torch.contiguous_format))
    module.__dict__.pop('_loss_fields', None)


def same_record(left, right) -> bool:
    """Compare repeated checkpoint entries, including tensor-valued preparation labels."""
    if left is right:
        return True
    if type(left) is not type(right):
        return False
    if isinstance(left, torch.Tensor):
        return left.dtype == right.dtype and left.device == right.device and torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same_record(left[k], right[k]) for k in left)
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(same_record(a, b) for a, b in zip(left, right, strict=True))
    return left == right
