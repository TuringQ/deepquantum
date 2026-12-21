"""Checks performed before PyTorch copies a prepared optical state into another module."""

import math
import warnings

import torch
from torch import nn

from ..bargmann import BargmannPolyExp
from ..state import BargmannState, BosonicState
from ._kernel import _is_fock_lift
from ._state import as_qec


def _fits_fock_input(module: nn.Module, state_dict: dict, prefix: str) -> bool:
    """Allow only complete one-mode Fock lifts within the original untrimmed input size."""
    if not isinstance(module, BargmannState) or getattr(module, '_fock_input_size', None) is None:
        return False
    parts = [state_dict.get(prefix + name) for name in ('mat_a', 'vec_b', 'coeff_c')]
    if not all(isinstance(t, torch.Tensor) for t in parts):
        return False
    a, b, c = parts
    if c.shape[:2] != module.coeff_c.shape[:2] or c.ndim not in (2, 3 + int(module.den_mat)):
        return False
    if c.ndim > 2 and (c.shape[2] != c.shape[-1] or c.shape[2] > module._fock_input_size):
        return False
    try:
        poly = BargmannPolyExp(a, b, c)
    except ValueError:
        return False
    if poly.nfree != 1 + int(module.den_mat) or poly.coeff_c.shape != c.shape:
        return False
    if not poly.naux:
        return not (a.any() or b.any())  # A trimmed vacuum has no auxiliary axes.
    return _is_fock_lift(poly, poly.aux_shape)


def check_buffers(module: nn.Module, state_dict: dict, prefix: str, assign: bool, finite: bool = False) -> None:
    """Check shapes and lossy casts before changing calibration or buffers."""
    resize = False
    for name, target in module.named_buffers(recurse=False):
        value = state_dict.get(prefix + name)
        if value is None:
            continue
        if value.shape != target.shape and not resize:
            resize = not finite and _fits_fock_input(module, state_dict, prefix)
            if not resize:
                raise RuntimeError(f'size mismatch for {prefix}{name}: expected {target.shape}, got {value.shape}')
        if assign:
            continue
        if value.is_complex() and not target.is_complex() and value.imag.any():
            raise ValueError(f'Cannot restore {prefix}{name} into a real buffer without losing its imaginary part')
        if finite and isinstance(module, BargmannState) and name == 'coeff_c':
            as_qec(module)._check_comb_precision(value, target.real.dtype)
        if isinstance(module, BosonicState) and name == 'weight':
            as_qec(module)._check_weight_precision(value, target.real.dtype)


def _mark_overlaps(group: list, overlap: set) -> None:
    """Mark possibly shared elements in a run of intersecting byte spans, sorted by address."""
    base, _, first = group[0]
    width = first.element_size()
    step = math.gcd(*first.stride())
    if step and all(
        t.element_size() == width and (start - base) % width == 0 and math.gcd(*t.stride()) == step
        for start, _, t in group
    ):
        # Regular interleaving: only equal offsets modulo the byte stride can collide.
        # Keep the furthest end for each offset. Any shorter overlapping span is already marked.
        furthest = {}
        for start, end, tensor in group:
            offset = start % (step * width)
            stop, other = furthest.get(offset, (0, None))
            if start < stop:
                overlap.update((tensor, other))
            if end > stop:
                furthest[offset] = (end, tensor)
        return

    # Mixed strides or element widths require pairwise checks within the active spans.
    active = []
    for start, end, tensor in group:
        active = [item for item in active if item[1] > start]
        for low, _, other in active:
            width = tensor.element_size()
            if width == other.element_size() and (start - low) % width == 0:
                step = math.gcd(*tensor.stride(), *other.stride())
                if step > 1 and (start - low) // width % step:
                    continue
            overlap.update((tensor, other))
        active.append((start, end, tensor))


def isolate_buffer_views(module: nn.Module, state_dict: dict, prefix: str) -> None:
    """Give independent overlapping buffers private storage before sequential copy_ calls."""
    spans = {}
    # Include unwritten neighbors too: a partial restore must not alter a missing factor.
    for owner in module.modules():
        for tensor in owner.buffers(recurse=False):
            if not tensor.numel() or tensor.is_meta:
                continue
            # data_ptr includes the view offset. Byte ranges also cover views of different dtypes.
            start = tensor.data_ptr()
            last = sum((n - 1) * s for n, s in zip(tensor.shape, tensor.stride(), strict=True))
            spans.setdefault(tensor.device, []).append((start, start + (last + 1) * tensor.element_size(), tensor))

    overlap = set()
    for entries in spans.values():
        entries.sort(key=lambda item: item[0])
        i = 0
        while i < len(entries):
            j, end = i + 1, entries[i][1]
            while j < len(entries) and entries[j][0] < end:
                end = max(end, entries[j][1])
                j += 1
            if j > i + 1:
                _mark_overlaps(entries[i:j], overlap)
            i = j

    if overlap:
        for path, tensor in module.named_buffers(remove_duplicate=False):
            # prepare_buffers already detaches computed buffers and warns about the old graph.
            if tensor in overlap and prefix + path in state_dict and tensor.grad_fn is None:
                parent, _, name = path.rpartition('.')
                copy = tensor.detach().clone(memory_format=torch.contiguous_format)
                setattr(module.get_submodule(parent), name, copy)


def prepare_buffers(module: nn.Module, state_dict: dict, prefix: str, assign: bool) -> None:
    """Restore a physical snapshot without retaining the receiving preparation graph."""
    if isinstance(module, BargmannState) and getattr(module, '_fock_input_size', None) is not None:
        # check_buffers validated the entire lift before any views or factors were modified.
        for name, tensor in module.named_buffers(recurse=False):
            value = state_dict.get(prefix + name)
            if value is not None and value.shape != tensor.shape:
                setattr(module, name, value if assign else tensor.new_empty(value.shape))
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
    if hasattr(module, '_loss_fields') and any(prefix + name in state_dict for name in module._buffers):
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
