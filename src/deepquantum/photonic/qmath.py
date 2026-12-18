"""Common functions"""

import itertools
import math
import warnings
from collections import Counter
from collections.abc import Callable, Generator, Sequence
from operator import index as operator_index
from typing import Any

import torch
from numpy.polynomial.legendre import leggauss
from torch import vmap
from torch.distributions.multivariate_normal import MultivariateNormal

import deepquantum.photonic as dqp

from ..qmath import block_sample, decimal_to_list, is_unitary, list_to_decimal, partial_trace
from .draw import plot_wigner
from .gradient import transmittance_grad as transmittance_grad
from .utils import mem_to_chunksize


def _times_i(value: torch.Tensor) -> torch.Tensor:
    """Multiply by the imaginary unit in the input's promoted dtype, including during MPS backward."""
    return value * torch.tensor(1j, dtype=torch.result_type(value, 1j), device=value.device)


def _normalize_coefficients(value: torch.Tensor) -> torch.Tensor:
    """Normalize nonzero coefficient rows without squaring their original scale."""
    magnitude = torch.maximum(value.real.abs(), value.imag.abs()) if value.is_complex() else value.abs()
    scaled = value / magnitude.amax(dim=-1, keepdim=True)
    return scaled / torch.linalg.vector_norm(scaled, dim=-1, keepdim=True)


def _spectrum_rows(value: Any, count: int, name: str) -> list[torch.Tensor]:
    """Read shared or per-input samples in double precision on CPU."""
    if isinstance(value, (list, tuple)) and value and torch.as_tensor(value[0], device='cpu').ndim:
        rows = value
    else:
        values = torch.as_tensor(value, device='cpu')
        rows = value if values.ndim == 2 else [value]
    result = []
    for row in rows:
        dtype = torch.complex128 if torch.as_tensor(row, device='cpu').is_complex() else torch.float64
        row = torch.as_tensor(row, dtype=dtype, device='cpu')
        if row.ndim > 1 or row.numel() == 0 or not torch.isfinite(row).all():
            raise ValueError(f'{name} must contain finite scalars or one-dimensional sample arrays.')
        result.append(row)
    if len(result) == 1:
        result *= count
    if len(result) != count:
        raise ValueError(f'{name} must be shared or have one row per delay.')
    return result


def _spectral_quadrature(knots: torch.Tensor, delay_span: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Integrate linear spectral amplitudes with at most one radian of relative delay per interval."""
    widths = knots.diff()
    counts = (2 * torch.pi * delay_span * widths).ceil().clamp_min(1)
    if not torch.isfinite(counts).all() or counts.sum() > 1_000_000:
        raise ValueError('The frequency range and delay span require more than one million integration intervals.')
    counts = counts.long()
    intervals = torch.arange(len(widths), device=knots.device).repeat_interleave(counts)
    offsets = torch.arange(len(intervals), device=knots.device) - (counts.cumsum(0) - counts).repeat_interleave(counts)
    steps = widths[intervals] / counts[intervals]
    left = knots[intervals] + offsets * steps
    nodes, weights = (torch.as_tensor(value, device=knots.device) for value in leggauss(8))
    samples = left[:, None] + steps[:, None] * (nodes + 1) / 2
    weights = steps[:, None] * weights / 2
    return samples.flatten(), weights.flatten()


def delay_coefficients(
    delays: Any,
    *,
    frequency_hz: Any,
    intensity: Any = None,
    amplitude: Any = None,
    phase: Any = None,
) -> torch.Tensor:
    r"""Expand delayed spectral modes in a common orthogonal basis.

    Given ``intensity`` and ``phase``, the spectral amplitude at frequency :math:`f` is
    :math:`u(f)=\sqrt{I(f)}e^{i\phi(f)}`; ``amplitude`` supplies :math:`u(f)` directly.
    A delay :math:`\tau` multiplies it by :math:`e^{-2\pi i f\tau}`.
    Amplitudes are linearly interpolated, zero outside each grid, and normalized by frequency integration.
    The grids must resolve the spectra and phases. Transverse profiles and polarization are assumed matched.
    See https://arxiv.org/pdf/1909.04294v2 Eq.(1) and https://dlmf.nist.gov/1.14.E1 Eq.(1.14.1).

    Include all sources and local oscillators in one call to share their basis.
    The first input defines the first basis mode. Subsequent modes span orthogonal residuals in input order.
    Residual norms below ten times float64 epsilon are discarded.

    Args:
        delays: A scalar or one-dimensional array of delays in seconds.
        frequency_hz: A shared frequency grid or a list of per-input grids, sorted internally.
            Frequencies must be distinct within each grid and use the same reference across inputs.
            Use float64 for optical frequencies.
        intensity: Nonnegative spectral density per Hz, with shape ``(nsample,)`` or ``(ninput, nsample)``,
            or a list of per-input arrays. Specify exactly one of ``intensity`` and ``amplitude``.
            Default: ``None``
        amplitude: Real or complex spectral amplitudes with the same layout as ``intensity``. Default: ``None``
        phase: Spectral phase in radians, used with ``intensity``. A scalar, shared array or per-input arrays.
            Shape ``(ninput, 1)`` specifies constant per-input phases. Default: ``None`` (zero phase)

    Returns:
        Normalized coefficient rows of shape ``(ninput, nsubmode)``, in CPU complex128.
        The overlap of rows :math:`i,j` of the returned matrix :math:`C` is :math:`\sum_k C_{ik}^* C_{jk}`.
    """
    if (intensity is None) == (amplitude is None):
        raise ValueError('Specify exactly one of intensity and amplitude.')
    if amplitude is not None and phase is not None:
        raise ValueError('phase is only used with intensity. Complex amplitude already includes its phase.')
    delays = _spectrum_rows(delays, 1, 'delays')[0].reshape(-1)
    if delays.is_complex():
        raise ValueError('delays must be real.')
    delays = delays - delays[0]
    count = len(delays)
    frequencies = _spectrum_rows(frequency_hz, count, 'frequency_hz')
    spectra = _spectrum_rows(intensity if amplitude is None else amplitude, count, 'spectrum')
    phases = _spectrum_rows(0.0 if phase is None else phase, count, 'phase')
    for j, (frequency, spectrum, phi) in enumerate(zip(frequencies, spectra, phases, strict=True)):
        if frequency.is_complex() or frequency.ndim != 1 or len(frequency) < 2:
            raise ValueError('Each frequency grid must contain at least two distinct real frequencies.')
        if spectrum.ndim != 1 or spectrum.shape != frequency.shape:
            raise ValueError('Each spectrum must match its frequency grid.')
        if amplitude is None:
            if spectrum.is_complex() or (spectrum < 0).any():
                raise ValueError('intensity must be real and nonnegative.')
            if phi.is_complex() or phi.numel() not in (1, len(frequency)):
                raise ValueError('Each phase must be real and scalar or match its frequency grid.')
            spectrum = torch.polar(spectrum.sqrt(), phi.expand_as(spectrum))
        if spectrum.abs().amax() == 0:
            raise ValueError('Each spectrum must be nonzero.')
        frequency, order = frequency.sort()
        if (frequency.diff() == 0).any():
            raise ValueError('Frequencies within each grid must be distinct.')
        frequencies[j] = frequency
        spectra[j] = _normalize_coefficients(spectrum[order])

    # Center frequencies before interpolation and retain their carrier phases separately.
    reference = frequencies[0][0]
    frequencies = [frequency - reference for frequency in frequencies]
    knots = torch.cat(frequencies).unique(sorted=True)
    grid, weights = _spectral_quadrature(knots, delays.max() - delays.min())
    samples = []
    for frequency, spectrum, delay in zip(frequencies, spectra, delays, strict=True):
        index = torch.searchsorted(frequency, grid).clamp(1, len(frequency) - 1)
        fraction = ((grid - frequency[index - 1]) / (frequency[index] - frequency[index - 1])).clamp(0, 1)
        value = spectrum[index - 1] * (1 - fraction) + spectrum[index] * fraction
        value = torch.where((grid >= frequency[0]) & (grid <= frequency[-1]), value, 0)
        value = value * torch.exp(-2j * torch.pi * grid * delay)
        samples.append(_normalize_coefficients(value * weights.sqrt()))

    # Two orthogonalization passes retain tiny residuals without subtracting 1 - |overlap|**2.
    basis, rows, origins = [], [], []
    for j, value in enumerate(samples):
        coefficients = value.new_zeros(len(basis))
        residual = value
        if basis:
            vectors = torch.stack(basis)
            for _ in range(2):
                correction = vectors.conj() @ residual
                coefficients = coefficients + correction
                residual = residual - correction @ vectors
        norm = torch.linalg.vector_norm(residual)
        if norm > 10 * torch.finfo(torch.float64).eps:
            basis.append(residual / norm)
            origins.append(j)
            coefficients = torch.cat([coefficients, norm.reshape(1)])
        rows.append(coefficients)
    coefficients = torch.stack([torch.nn.functional.pad(row, (0, len(basis) - len(row))) for row in rows])
    carrier = torch.exp(-2j * torch.pi * torch.fmod(reference * delays, 1))
    coefficients = coefficients * carrier[:, None] * carrier[origins].conj()[None, :]
    return _normalize_coefficients(coefficients)


def _fock_isometry(coefficients: torch.Tensor, cutoff: int) -> torch.Tensor:
    """Return the Fock isometry for a normalized orthogonal-basis coefficient vector.

    Output axes index occupations in each orthogonal basis mode, followed by the input photon number.
    Each axis has size ``cutoff``.

    See https://arxiv.org/pdf/quant-ph/0406127v1 Eq.(14), specialized to one occupied input mode.
    """
    nsubmode = len(coefficients)
    vacuum = coefficients.new_zeros([cutoff] * nsubmode)
    vacuum[(0,) * nsubmode] = 1
    ladder = torch.arange(1, cutoff, dtype=coefficients.real.dtype, device=coefficients.device).sqrt()
    columns = [vacuum]
    for n in range(1, cutoff):
        column = torch.zeros_like(vacuum)
        for k in range(nsubmode):
            shape = [1] * nsubmode
            shape[k] = cutoff - 1
            raised = columns[-1].narrow(k, 0, cutoff - 1) * ladder.reshape(shape)
            raised = torch.nn.functional.pad(raised, (0, 0) * (nsubmode - k - 1) + (1, 0))
            column = column + coefficients[k] * raised
        # |n_c> = sum_k c_k a_k^dagger |(n-1)_c> / sqrt(n).
        columns.append(column / math.sqrt(n))
    return torch.stack(columns, -1)


def dirac_rep(state: torch.Tensor, den_mat: bool = False, topk: int = 5) -> dict:
    """Convert the batched Fock state tensors to the dictionary of Dirac representation."""
    dirac_dict = {}
    for i in range(state.shape[0]):  # consider batch
        state_i = state[i]
        abs_state = abs(state_i).flatten()
        top_vals, top_indices = torch.topk(abs_state, k=min(len(abs_state), topk))
        coords = torch.stack(torch.unravel_index(top_indices, state_i.shape), dim=1)
        dirac_lst = []
        for val, idx_coords in zip(top_vals, coords, strict=True):
            if val <= 1e-5:
                continue
            idx = idx_coords.tolist()
            use_comma = any(x > 9 for x in idx)
            coeff = state_i[tuple(idx)].item()
            if den_mat:
                idx1 = idx[: len(idx) // 2]
                idx2 = idx[len(idx) // 2 :]
                state_b1 = ','.join(map(str, idx1)) if use_comma else ''.join(map(str, idx1))
                state_b2 = ','.join(map(str, idx2)) if use_comma else ''.join(map(str, idx2))
                state_str = f'{coeff:+6.3f}|{state_b1}><{state_b2}|'
            else:
                state_b = ','.join(map(str, idx)) if use_comma else ''.join(map(str, idx))
                state_str = f'{coeff:+6.3f}|{state_b}>'
            dirac_lst.append(state_str)
        dirac = ' '.join(dirac_lst)
        dirac_dict[f'state_{i}'] = dirac[1:] if dirac[0] == '+' else dirac
    return dirac_dict


def sort_dict_fock_basis(state_dict: dict, idx: int = 0) -> dict:
    """Sort the dictionary of Fock basis states in the descending order of probabilities."""
    sort_list = sorted(state_dict.items(), key=lambda t: abs(t[1][idx]), reverse=True)
    sorted_dict = {}
    for key, value in sort_list:
        sorted_dict[key] = value
    return sorted_dict


def group_probabilities(probabilities: dict | torch.Tensor, groups: list[list[int]]) -> dict:
    """Sum photon-count probabilities over unresolved orthogonal basis modes of each spatial mode.

    ``groups`` must partition all modes, in the desired order of spatial outputs.
    Input is the probability dictionary or dense probability tensor returned by
    ``cir(is_prob=True)``. Tensor input has shape ``(batch, cutoff, ..., cutoff)``
    or omits the batch dimension. Output keys are spatial Fock states and values
    retain the input batch dimensions and gradients. Probabilities are summed,
    never amplitudes. Truncation mass is preserved without renormalization.
    """
    wires = [wire for group in groups for wire in group]
    nmode = len(wires)
    if not groups or any(not group for group in groups) or sorted(wires) != list(range(nmode)):
        raise ValueError('groups must partition consecutive mode indices without duplicates.')
    if isinstance(probabilities, torch.Tensor):
        if probabilities.is_complex() or probabilities.ndim not in (nmode, nmode + 1):
            raise ValueError('Expected real probability tensors with one optional batch dimension.')
        if probabilities.ndim == nmode:
            probabilities = probabilities.unsqueeze(0)
        items = (
            (pattern, probabilities[(slice(None),) + pattern])
            for pattern in itertools.product(*(range(size) for size in probabilities.shape[1:]))
        )
    else:
        items = ((tuple(key.state.tolist()), value) for key, value in probabilities.items())
    result = {}
    for pattern, value in items:
        if isinstance(value, complex) or isinstance(value, torch.Tensor) and value.is_complex():
            raise ValueError('Group probabilities, not complex amplitudes.')
        if len(pattern) != nmode:
            raise ValueError('groups must cover every input mode.')
        counts = [sum(pattern[wire] for wire in group) for group in groups]
        key = dqp.FockState(counts)
        result[key] = result.get(key, 0) + value
    return result


def _condition_fock_on_counts(
    state: torch.Tensor,
    nmode: int,
    cutoff: int,
    measured: list[list[int]],
    photons: list[int],
    keep: list[int],
    detector: str = 'pnrd',
    den_mat: bool = False,
    *,
    normalize: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the conditional Fock density matrix and event weight for PNR or threshold counts.

    See https://arxiv.org/pdf/1902.02323v2 Eq.(24) and Eq.(109) for PNR projection and probability.
    Here each unresolved event sums resolved projectors, with unretained modes traced out.
    """
    rest = [wire for wire in range(nmode) if wire not in keep]
    order = keep + rest
    positions = [[rest.index(wire) for wire in group] for group in measured]
    counts = torch.tensor(
        [
            [sum(pattern[i] for i in group) for group in positions]
            for pattern in itertools.product(range(cutoff), repeat=len(rest))
        ],
        device=state.device,
    )
    outcomes = torch.tensor(photons, device=state.device)
    if detector == 'pnrd':
        weights = (counts == outcomes).all(-1)
    elif detector == 'threshold':
        weights = ((counts > 0) == outcomes).all(-1)
    else:
        raise NotImplementedError(f'Fock post-selection does not support detector={detector!r}')
    nkeep, nrest = cutoff ** len(keep), cutoff ** len(rest)
    state = state.reshape([-1] + [cutoff] * nmode * (2 if den_mat else 1))
    axes = [0] + [w + 1 for w in order]
    # Apply each diagonal POVM weight once before tracing the measured modes.
    if den_mat:
        axes += [w + nmode + 1 for w in order]
        state = state.permute(axes).reshape(-1, nkeep, nrest, nkeep, nrest)
        density = (state.diagonal(dim1=2, dim2=4) * weights).sum(-1)
    else:
        state = state.permute(axes).reshape(-1, nkeep, nrest)
        selected = state * weights
        density = selected @ selected.mH
    probability = density.diagonal(dim1=-2, dim2=-1).sum(-1).real
    if normalize:
        if (probability <= 0).any():
            raise ValueError('Cannot normalize a zero-probability event.')
        density = density / probability[:, None, None]
    return density.reshape([-1] + [cutoff] * (2 * len(keep))), probability


def _fock_conditional_blocks(
    state: torch.Tensor, nmode: int, cutoff: int, measured: list[int], keep: list[int], den_mat: bool = False
) -> torch.Tensor:
    """Return unnormalized retained density blocks for every resolved PNR outcome.

    Output axes are (batch, measured photon counts..., retained ket, retained bra).
    Empty keep gives event probabilities in 1 x 1 blocks. No division by the
    event probability is performed, so impossible allocations remain valid zeros.

    See https://arxiv.org/pdf/1902.02323v2 Eq.(97) for the resolved PNR conditional operator.
    This implementation contracts Fock coefficients directly and traces unretained modes.
    """
    rest = [w for w in range(nmode) if w not in keep and w not in measured]
    order = keep + measured + rest
    k, p, r = cutoff ** len(keep), cutoff ** len(measured), cutoff ** len(rest)
    state = state.reshape([-1] + [cutoff] * nmode * (2 if den_mat else 1))
    axes = [0] + [w + 1 for w in order]
    if den_mat:
        axes += [w + nmode + 1 for w in order]
        state = state.permute(axes).reshape(-1, k, p, r, k, p, r)
        state = state.diagonal(dim1=3, dim2=6).sum(-1)
        density = state.diagonal(dim1=2, dim2=4).movedim(-1, 1)
    else:
        state = state.permute(axes).reshape(-1, k, p, r).transpose(1, 2)
        density = state @ state.mH
    return density.reshape([-1] + [cutoff] * len(measured) + [k, k])


def _group_count_axes(
    values: torch.Tensor,
    groups: list[list[int]],
    limits: list[int] | None = None,
    operators: bool = False,
) -> torch.Tensor:
    """Sum resolved count axes per spatial port, preserving optional retained operators."""
    end = -2 if operators else None
    sizes = values.shape[1:end]
    if not sizes:
        return values
    shape = [1 + sum(sizes[k] - 1 for k in group) for group in groups]
    if limits is not None:
        shape = [min(size, count + 1) for size, count in zip(shape, limits, strict=True)]
    coordinates = torch.stack(
        torch.meshgrid(*(torch.arange(n, device=values.device) for n in sizes), indexing='ij'), -1
    ).reshape(-1, len(sizes))
    counts = torch.stack([coordinates[:, group].sum(-1) for group in groups], -1)
    valid = (counts < torch.tensor(shape, device=values.device)).all(-1)
    strides = torch.tensor([math.prod(shape[i + 1 :]) for i in range(len(shape))], device=values.device)
    index = torch.where(valid, (counts * strides).sum(-1), 0)
    flattened = values.reshape(values.shape[0], math.prod(sizes), -1) * valid[None, :, None]
    result = values.new_zeros(values.shape[0], math.prod(shape), flattened.shape[-1])
    result = result.scatter_add(1, index[None, :, None].expand_as(flattened), flattened)
    return result.reshape([values.shape[0]] + shape + (list(values.shape[-2:]) if operators else []))


def _convolve_counts(
    left: torch.Tensor,
    right: torch.Tensor,
    limits: list[int] | None = None,
    operators: bool = False,
) -> torch.Tensor:
    r"""Convolve count distributions, optionally tensoring their retained operators.

    A leading batch axis is followed by one count axis per detector. With
    ``operators=True``, the last two axes are retained ket/bra axes. Optional limits
    discard counts above a target event. Direct products and scatter-add avoid
    FFT cancellation in very small herald probabilities.

    For independent blocks, :math:`P(n)=\sum_{a+b=n} P_L(a)P_R(b)`.
    Retained states replace each scalar product by :math:`A_L(a)\otimes A_R(b)`.
    See https://arxiv.org/pdf/1012.0262v2, the convolution discussion following Eq.(19).
    """
    end = -2 if operators else None
    a, b = left.shape[1:end], right.shape[1:end]
    if not a and not b:
        if not operators:
            return left * right
        size = left.shape[-1] * right.shape[-1]
        return torch.einsum('bij,bkl->bikjl', left, right).reshape(-1, size, size)
    shape = [x + y - 1 for x, y in zip(a, b, strict=True)]
    if limits is not None:
        shape = [min(size, n + 1) for size, n in zip(shape, limits, strict=True)]
    device = left.device
    ca = torch.stack(torch.meshgrid(*(torch.arange(n, device=device) for n in a), indexing='ij'), -1).reshape(
        -1, len(a)
    )
    cb = torch.stack(torch.meshgrid(*(torch.arange(n, device=device) for n in b), indexing='ij'), -1).reshape(
        -1, len(b)
    )
    counts = ca[:, None] + cb[None, :]
    valid = (counts < torch.tensor(shape, device=device)).all(-1).flatten()
    strides = torch.tensor([math.prod(shape[i + 1 :]) for i in range(len(shape))], device=device)
    indices = (counts * strides).sum(-1).flatten()
    indices = torch.where(valid, indices, torch.zeros_like(indices))
    batch = torch.broadcast_shapes(left.shape[:1], right.shape[:1])[0]
    if operators:
        k, nright = left.shape[-1], right.shape[-1]
        left, right = left.reshape(-1, math.prod(a), k, k), right.reshape(-1, math.prod(b), nright, nright)
        values = torch.einsum('baij,bckl->bacikjl', left, right).reshape(batch, -1, (k * nright) ** 2)
    else:
        values = (left.reshape(-1, math.prod(a), 1) * right.reshape(-1, 1, math.prod(b))).reshape(batch, -1, 1)
    values = values * valid[None, :, None]
    result = values.new_zeros(batch, math.prod(shape), values.shape[-1])
    result = result.scatter_add(1, indices[None, :, None].expand_as(values), values)
    return result.reshape([batch] + shape + ([k * nright, k * nright] if operators else []))


def sub_matrix(
    u: torch.Tensor, input_state: torch.Tensor, output_state: torch.Tensor, *, nphoton: int | None = None
) -> torch.Tensor:
    """Get the submatrix for calculating the transfer amplitude and transfer probabilities.

    The rows are chosen according to the output state and the columns are chosen according to the input state.

    Args:
        u: The unitary matrix.
        input_state: The input state.
        output_state: The output state.
        nphoton: Common photon count when batching input or output patterns with ``vmap``.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore')  # local warning
        u1 = torch.repeat_interleave(u, output_state, dim=0, output_size=nphoton)
        u2 = torch.repeat_interleave(u1, input_state, dim=-1, output_size=nphoton)
    return u2


def permanent(mat: torch.Tensor) -> torch.Tensor:
    """Calculate the permanent."""
    shape = mat.shape
    if mat.numel() == 0:
        if shape[0] == shape[1] == 0:
            return torch.tensor(1, dtype=mat.dtype, device=mat.device)
        else:
            return torch.tensor(0, dtype=mat.dtype, device=mat.device)
    if len(mat.size()) == 0:
        return mat
    if shape[0] == 1:
        return mat[0, 0]
    if shape[0] == 2:
        return mat[0, 0] * mat[1, 1] + mat[0, 1] * mat[1, 0]
    if shape[0] == 3:
        return (
            mat[0, 2] * mat[1, 1] * mat[2, 0]
            + mat[0, 1] * mat[1, 2] * mat[2, 0]
            + mat[0, 2] * mat[1, 0] * mat[2, 1]
            + mat[0, 0] * mat[1, 2] * mat[2, 1]
            + mat[0, 1] * mat[1, 0] * mat[2, 2]
            + mat[0, 0] * mat[1, 1] * mat[2, 2]
        )
    return permanent_ryser(mat)


def create_subset(num_coincidence: int) -> Generator[torch.Tensor, None, None]:
    r"""Create all subsets from :math:`\{1,2,...,n\}`."""
    for k in range(1, num_coincidence + 1):
        yield from _subset_chunks(num_coincidence, k, None)


def _subset_chunks(n: int, k: int, chunk_size: int | None) -> Generator[torch.Tensor, None, None]:
    """Generate Ryser subset indices a chunk at a time, in lexicographic order."""
    subsets = itertools.combinations(range(n), k)
    count = math.comb(n, k)
    if chunk_size is None or chunk_size >= count:
        yield torch.tensor(list(subsets), dtype=torch.long)
    else:
        if chunk_size <= 0:
            raise ValueError('chunk_size must be positive')
        for _ in range(0, count, chunk_size):
            yield torch.tensor(list(itertools.islice(subsets, chunk_size)), dtype=torch.long)


def get_powerset(n: int) -> list:
    r"""Get the powerset of :math:`\{0,1,...,n-1\}`."""
    powerset = []
    for k in range(n + 1):
        subset = []
        for i in itertools.combinations(range(n), k):
            subset.append(list(i))
        powerset.append(subset)
    return powerset


def permanent_ryser(mat: torch.Tensor) -> torch.Tensor:
    """Calculate the permanent by Ryser's formula."""

    def subset_product(indices: torch.Tensor) -> torch.Tensor:
        return mat[:, indices].sum(-1).prod()

    batch_product = vmap(subset_product)
    n = mat.shape[0]
    value_perm = 0
    for k in range(1, n + 1):
        chunk_size = mem_to_chunksize(mat.device, mat.dtype, elements_per_subset=n * k)
        values = [batch_product(subset) for subset in _subset_chunks(n, k, chunk_size)]
        # Reduce in the same subset order for every chunk size.
        terms = values[0] if len(values) == 1 else torch.cat(values)
        value_perm += (-1) ** k * terms.sum()
    return (-1) ** n * value_perm


def product_factorial(state: torch.Tensor, power: float = 1.0) -> torch.Tensor:
    r"""Return the factorial product raised to ``power``, evaluating the power in log space.

    Integer photon counts produce float64 results, or float32 on MPS.
    Floating inputs retain their dtype.

    See https://dlmf.nist.gov/5.4.E1 Eq.(5.4.1) for :math:`n!=\Gamma(n+1)`.
    For exponent :math:`p` (``power``), evaluate :math:`\exp[p\sum_j\ln\Gamma(n_j+1)]`
    without forming the unpowered factorial product.

    Args:
        state: Photon counts, with modes along the final axis.
        power: Exponent applied to the factorial product. Default: 1.0
    """
    log_value = torch.lgamma(state.cpu().double() + 1).sum(-1, keepdim=True)
    dtype = state.dtype
    if not state.is_floating_point():
        dtype = torch.float32 if state.device.type == 'mps' else torch.float64
    return torch.exp(power * log_value).to(device=state.device, dtype=dtype)


def fock_combinations(nmode: int, nphoton: int, cutoff: int | None = None, nancilla: int = 0) -> list[list[int]]:
    """Generate all possible combinations of Fock states for a given number of modes, photons, and cutoff.

    Args:
        nmode: The number of modes in the system.
        nphoton: The total number of photons in the system.
        cutoff: The Fock space truncation. Default: ``None``
        nancilla: The number of ancilla modes (NOT limited by ``cutoff``). Default: ``0``

    Returns:
        A list of all possible Fock states, each represented by a list of occupation numbers for each mode.

    Examples:
        >>> fock_combinations(2, 3)
        [[0, 3], [1, 2], [2, 1], [3, 0]]
        >>> fock_combinations(3, 2)
        [[0, 0, 2], [0, 1, 1], [0, 2, 0], [1, 0, 1], [1, 1, 0], [2, 0, 0]]
        >>> fock_combinations(4, 4, 2)
        [[1, 1, 1, 1]]
    """
    if cutoff is None:
        cutoff = nphoton + 1
    result = []

    def backtrack(state: list[int], length: int, num_sum: int) -> None:
        """A helper function that uses backtracking to generate all possible Fock states.

        Args:
            state: The current Fock state being constructed.
            length: The remaining number of modes to be filled.
            num_sum: The remaining number of photons to be distributed.
        """
        if length == 0:
            if num_sum == 0:
                result.append(state)
            return
        # Determine the effective length for cutoff
        effective_length = length - nancilla
        # skip iterations if remaining photons exceed the remaining cutoff
        if nancilla == 0 and num_sum > (cutoff - 1) * effective_length:
            return
        for i in range(min((num_sum + 1), cutoff) if effective_length > 0 else (num_sum + 1)):
            backtrack(state + [i], length - 1, num_sum - i)

    backtrack([], nmode, nphoton)
    return result


def ladder_ops(
    cutoff: int, dtype: torch.dtype = torch.cfloat, device: str | torch.device = 'cpu'
) -> tuple[torch.Tensor, torch.Tensor]:
    """Get the matrix representation of the annihilation and creation operators."""
    sqrt = torch.arange(1, cutoff, dtype=dtype, device=device) ** 0.5
    a = torch.diag(sqrt, diagonal=1)
    ad = a.mH  # share the memory
    return a, ad


def shift_func(lst: list, nstep: int) -> list:
    """Shift a list by a number of steps.

    If ``nstep`` is positive, it shifts to the left.
    """
    if len(lst) <= 1:
        return lst
    nstep = nstep % len(lst)
    return lst[nstep:] + lst[:nstep]


def xxpp_to_xpxp(matrix: torch.Tensor) -> torch.Tensor:
    """Transform the representation in ``xxpp`` ordering to the representation in ``xpxp`` ordering."""
    nmode = matrix.shape[-2] // 2
    idx = torch.arange(2 * nmode, device=matrix.device).reshape(2, nmode).T.flatten()
    if matrix.shape[-1] == 2 * nmode:
        return matrix[..., idx[:, None], idx]
    elif matrix.shape[-1] == 1:
        return matrix[..., idx, :]


def xpxp_to_xxpp(matrix: torch.Tensor) -> torch.Tensor:
    """Transform the representation in ``xpxp`` ordering to the representation in ``xxpp`` ordering."""
    nmode = matrix.shape[-2] // 2
    idx = torch.arange(2 * nmode, device=matrix.device).reshape(nmode, 2).T.flatten()
    if matrix.shape[-1] == 2 * nmode:
        return matrix[..., idx[:, None], idx]
    elif matrix.shape[-1] == 1:
        return matrix[..., idx, :]


def quadrature_to_ladder(tensor: torch.Tensor, symplectic: bool = False) -> torch.Tensor:
    """Transform the representation in ``xxpp`` ordering to the representation in ``aaa^+a^+`` ordering.

    Args:
        tensor: The input tensor in ``xxpp`` ordering.
        symplectic: Whether the transformation is applied for symplectic matrix or Gaussian state.
            Default: ``False`` (which means covariance matrix or displacement vector)
    """
    nmode = tensor.shape[-2] // 2
    tensor = tensor + 0j
    identity = torch.eye(nmode, dtype=tensor.dtype, device=tensor.device)
    omega = torch.cat([torch.cat([identity, identity * 1j], dim=-1), torch.cat([identity, identity * -1j], dim=-1)])
    if tensor.shape[-1] == 2 * nmode:
        if symplectic:
            return omega @ tensor @ omega.mH / 2  # inversed omega
        else:
            return omega @ tensor @ omega.mH * dqp.kappa**2 / dqp.hbar
    elif tensor.shape[-1] == 1:
        return omega @ tensor * dqp.kappa / dqp.hbar**0.5


def ladder_to_quadrature(tensor: torch.Tensor, symplectic: bool = False) -> torch.Tensor:
    """Transform the representation in ``aaa^+a^+`` ordering to the representation in ``xxpp`` ordering.

    Args:
        tensor: The input tensor in ``aaa^+a^+`` ordering.
        symplectic: Whether the transformation is applied for symplectic matrix or Gaussian state.
            Default: ``False`` (which means covariance matrix or displacement vector)
    """
    nmode = tensor.shape[-2] // 2
    tensor = tensor + 0j
    identity = torch.eye(nmode, dtype=tensor.dtype, device=tensor.device)
    omega = torch.cat([torch.cat([identity, identity], dim=-1), torch.cat([identity * -1j, identity * 1j], dim=-1)])
    if tensor.shape[-1] == 2 * nmode:
        if symplectic:
            return (omega @ tensor @ omega.mH).real / 2  # inversed omega
        else:
            return (omega @ tensor @ omega.mH).real * dqp.hbar / (4 * dqp.kappa**2)
    elif tensor.shape[-1] == 1:
        return (omega @ tensor).real * dqp.hbar**0.5 / (2 * dqp.kappa)


def _moment_index(value: Any) -> int:
    """Read an integer wire index or exponent, rejecting booleans."""
    if isinstance(value, bool) or (isinstance(value, torch.Tensor) and value.dtype == torch.bool):
        raise TypeError('Expected an integer, got a boolean')
    return operator_index(value)


def _moment_wires(wires: int | list[int] | None, nmode: int) -> list[int]:
    """Validate distinct mode indices, preserving their readout order."""
    if wires is None:
        wires = list(range(nmode))
    elif not isinstance(wires, (list, tuple)):
        wires = [wires]
    try:
        wires = [_moment_index(wire) for wire in wires]
    except TypeError as exc:
        raise ValueError('wires must contain integer mode indices') from exc
    if not wires or any(wire < 0 or wire >= nmode for wire in wires) or len(set(wires)) != len(wires):
        raise ValueError('wires must contain distinct valid mode indices (one entry per mode in a joint readout)')
    return wires


def _quadrature_angles(phi: Any, nwire: int, like: torch.Tensor, *, flatten: bool = False) -> torch.Tensor:
    """Get one angle per selected mode, optionally flattening legacy mean-readout inputs."""
    options = {'dtype': like.real.dtype, 'device': like.device}
    if isinstance(phi, (list, tuple)) and len(phi):
        values = [torch.as_tensor(angle, **options) for angle in phi]
        angles = torch.stack([value.squeeze() for value in values] if flatten else values)
    else:
        angles = torch.as_tensor(0.0 if phi is None else phi, **options)
    if flatten and angles.ndim > 1:
        angles = angles.flatten()
    if angles.ndim > 1 or angles.numel() not in (1, nwire):
        raise ValueError('phi must be a shared angle or one angle per selected wire')
    return angles.expand(nwire)


def _project_quadrature_mean(first: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Rotate xxpp means along the selected angles without allocating a projection matrix."""
    x, p = first.chunk(2, dim=-2)
    return x * angles.cos()[:, None] + p * angles.sin()[:, None]


def _project_quadrature_moments(
    second: torch.Tensor, first: torch.Tensor, phi: Any
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project xxpp first and second moments onto one quadrature per selected mode."""
    angles = _quadrature_angles(phi, first.shape[-2] // 2, first)
    projection = torch.cat([angles.cos().diag(), angles.sin().diag()], dim=-1)
    return projection @ second @ projection.mT, projection @ first


def _quadrature_mean_ladder(alpha: torch.Tensor, phi: Any) -> torch.Tensor:
    """Rotate annihilation means into quadrature units, retaining their state weight."""
    angles = _quadrature_angles(phi, alpha.shape[-1], alpha, flatten=True)
    mean = (alpha * torch.exp(-1j * angles)).real
    return (dqp.hbar**0.5 / dqp.kappa * mean).unsqueeze(-1)


def _moment_powers(powers: Sequence[Sequence[int]] | torch.Tensor, nwire: int) -> list[tuple[int, ...]]:
    """Validate the exponents of each requested quadrature product, preserving row order."""
    if isinstance(powers, torch.Tensor):
        powers = powers.tolist()
    terms = []
    try:
        for row in powers:
            term = tuple(map(_moment_index, row))
            if len(term) != nwire or min(term) < 0:
                raise ValueError('powers requires one nonnegative integer per selected wire in each row')
            terms.append(term)
    except TypeError as exc:
        raise ValueError('powers must be rows of nonnegative integers') from exc
    if not terms:
        raise ValueError('powers must contain at least one row')
    return terms


def _first_order_indices(powers: list[tuple[int, ...]]) -> list[int] | None:
    """Return the requested mean columns in order if every product has degree one."""
    if all(sum(row) == 1 for row in powers):
        return [row.index(1) for row in powers]
    return None


def _wick_moments(
    cov: torch.Tensor, mean: torch.Tensor, powers: list[tuple[int, ...]], *, weight: torch.Tensor | None = None
) -> torch.Tensor:
    """Evaluate raw Gaussian moments by removing a single factor or a Wick pair from each product."""

    def lower(order: tuple[int, ...], wire: int) -> tuple[int, ...]:
        return order[:wire] + (order[wire] - 1,) + order[wire + 1 :]

    # Follow only the lower orders needed by these requests, then evaluate them from the identity up.
    zero = (0,) * mean.shape[-1]
    pending = list(powers)
    # The first-nonzero policy uses fewer entries up to (3, 3), then breaks even at (4, 4).
    balance_pair = weight is not None and len(zero) == 2 and max(map(sum, powers)) > 8
    dependencies = {}
    while pending:
        order = pending.pop()
        if order == zero or order in dependencies:
            continue
        # For a pair starting at (k, k), removing from the larger entry keeps abs(i - j) <= 2.
        # Only O(k) submoments are then needed, instead of a triangular O(k^2) table.
        i = int(order[1] > order[0]) if balance_pair else next(j for j, count in enumerate(order) if count)
        rest = lower(order, i)
        pairs = [(j, count, lower(rest, j)) for j, count in enumerate(rest) if count]
        dependencies[order] = i, rest, pairs
        pending.append(rest)
        pending.extend(other for _, _, other in pairs)

    # Wick recursion is linear in the lower moments. Seed it with the weight so a large
    # unweighted product never has to be formed before multiplying by a tiny or zero weight.
    moments = {zero: mean.new_ones(mean.shape[:-1]) if weight is None else weight.to(mean.dtype)}
    # Reuse each selected view so backward does not scatter an identical index at every order.
    singles = {}
    entries = {}
    for order in sorted(dependencies, key=sum):
        i, rest, pairs = dependencies[order]
        if i not in singles:
            singles[i] = mean[..., i]
        value = singles[i] * moments[rest]
        for j, count, other in pairs:
            # Keep the original upper-triangular source even when removing the larger index first.
            key = (i, j) if i <= j else (j, i)
            if key not in entries:
                entries[key] = cov[..., key[0], key[1]]
            value = value + count * entries[key] * moments[other]
        moments[order] = value
    return torch.stack([moments[order] for order in powers], dim=-1)


def _moment_weight(weight: torch.Tensor, normalize: bool) -> torch.Tensor:
    """Validate and broadcast the state weight over quadrature coordinates."""
    if not bool(torch.isfinite(weight).all()):
        raise ValueError('Moments require a finite state weight')
    if normalize and bool((weight.real <= 0).any()):
        raise ValueError('Normalized moments require a positive state weight')
    return weight.real[..., None, None]


def _quadrature_moments_from_raw(
    second: torch.Tensor,
    first: torch.Tensor,
    weight: torch.Tensor,
    *,
    centered: bool = True,
    normalize: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Center and normalize weighted quadrature moments independently."""
    weight = _moment_weight(weight, normalize)
    if centered:
        # A zero-probability event contributes zero to unnormalized centered moments.
        denominator = torch.where(weight == 0, torch.ones_like(weight), weight)
        # Divide before multiplying to avoid underflow for small event weights.
        second = second - first @ (first / denominator).mT
    if normalize:
        second, first = second / weight, first / weight
    return second, first


def _quadrature_moments_ladder(
    alpha: torch.Tensor,
    normal: torch.Tensor,
    anomalous: torch.Tensor,
    weight: torch.Tensor,
    *,
    centered: bool = True,
    normalize: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Convert unnormalized ladder moments to ``xxpp`` quadrature moments.

    ``alpha`` stores :math:`\operatorname{Tr}(\rho a_i)`, ``normal`` stores
    :math:`\operatorname{Tr}(\rho a_i^\dagger a_j)` and ``anomalous`` stores
    :math:`\operatorname{Tr}(\rho a_i a_j)`. The last two axes of the latter tensors
    follow the mode order of ``alpha``. A leading batch axis is preserved.

    See https://arxiv.org/pdf/2209.06069v5 Eqs.(4), (11) and (12).
    Here :math:`\hbar_{\mathrm{paper}}=\hbar/(2\kappa^2)`.
    """
    scale = dqp.hbar / (4 * dqp.kappa**2)
    eye = torch.eye(alpha.shape[-1], dtype=alpha.real.dtype, device=alpha.device) * weight[..., None, None]
    xx = scale * (2 * (anomalous.real + normal.real) + eye)
    pp = scale * (2 * (normal.real - anomalous.real) + eye)
    xp = 2 * scale * (anomalous.imag + normal.imag)
    second = torch.cat([torch.cat([xx, xp], dim=-1), torch.cat([xp.mT, pp], dim=-1)], dim=-2)
    mean = 2 * scale**0.5 * torch.cat([alpha.real, alpha.imag], dim=-1).unsqueeze(-1)
    return _quadrature_moments_from_raw(second, mean, weight, centered=centered, normalize=normalize)


def quadrature_moments_fock(
    state: torch.Tensor,
    nmode: int,
    cutoff: int,
    wires: list[int],
    den_mat: bool = False,
    *,
    centered: bool = True,
    normalize: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Get ``xxpp`` quadrature moments from a Fock state tensor.

    Normally ordered ladder moments retain the vacuum commutator at the cutoff
    boundary. Pure inputs are evaluated without constructing a density matrix.
    ``centered`` selects covariance or uncentered second moments.
    ``normalize`` divides both returned tensors by the state weight.
    """
    state = state.reshape([-1] + [cutoff] * nmode * (2 if den_mat else 1))
    factors = torch.arange(1, cutoff, dtype=state.real.dtype, device=state.device).sqrt()

    def lower(tensor: torch.Tensor, axis: int) -> torch.Tensor:
        shape = [1] * tensor.ndim
        shape[axis] = cutoff - 1
        value = tensor.narrow(axis, 1, cutoff - 1) * factors.reshape(shape)
        return torch.cat([value, torch.zeros_like(tensor.narrow(axis, 0, 1))], dim=axis)

    def expectation(tensor: torch.Tensor) -> torch.Tensor:
        if den_mat:
            return tensor.reshape(-1, cutoff**nmode, cutoff**nmode).diagonal(dim1=-2, dim2=-1).sum(-1)
        return (state.conj() * tensor).flatten(1).sum(-1)

    weight = expectation(state).real
    lowered = [lower(state, wire + 1) for wire in wires]
    alpha = torch.stack([expectation(value) for value in lowered], dim=-1)
    normal, anomalous = [], []
    for i, wire in enumerate(wires):
        row = []
        for value in lowered:
            if den_mat:
                row.append(expectation(lower(value, wire + nmode + 1)))
            else:
                row.append((lowered[i].conj() * value).flatten(1).sum(-1))
        normal.append(torch.stack(row, dim=-1))
        anomalous.append(torch.stack([expectation(lower(value, wire + 1)) for value in lowered], dim=-1))
    normal = torch.stack(normal, dim=-2)
    anomalous = torch.stack(anomalous, dim=-2)
    return _quadrature_moments_ladder(alpha, normal, anomalous, weight, centered=centered, normalize=normalize)


def _gaussian_marginal(state: list[torch.Tensor], wires: list[int]) -> list[torch.Tensor]:
    """Select the joint covariance and mean on the requested wires in xxpp order."""
    cov, mean = state
    nmode = cov.shape[-1] // 2
    if wires == list(range(nmode)):
        return state
    idx = torch.tensor(wires + [w + nmode for w in wires], dtype=torch.long, device=cov.device)
    return [cov[..., idx[:, None], idx], mean[..., idx, :]]


def _photon_number_mean_var_gaussian(cov: torch.Tensor, mean: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Get the expectation value and variance of the photon number for single-mode Gaussian states."""
    coef = dqp.kappa**2 / dqp.hbar
    cov = cov.reshape(-1, 2, 2)
    mean = mean.reshape(-1, 2, 1)
    exp = coef * (vmap(torch.trace)(cov) + (mean.mT @ mean).squeeze()) - 1 / 2
    var = coef**2 * (vmap(torch.trace)(cov @ cov) + 2 * (mean.mT @ cov.to(mean.dtype) @ mean).squeeze()) * 2 - 1 / 4
    return exp, var


def _photon_number_mean_var_bosonic(
    cov: torch.Tensor, mean: torch.Tensor, weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Get the expectation value and variance of the photon number for single-mode Bosonic states."""
    shape_cov = cov.shape
    shape_mean = mean.shape
    cov = cov.reshape(*shape_cov[:2], 2, 2).reshape(-1, 2, 2)
    mean = mean.reshape(*shape_mean[:2], 2, 1).reshape(-1, 2, 1)
    exp_gaussian, var_gaussian = _photon_number_mean_var_gaussian(cov, mean)
    exp_gaussian = exp_gaussian.reshape(shape_cov[:2])
    var_gaussian = var_gaussian.reshape(shape_cov[:2])
    exp = (weight * exp_gaussian).sum(-1)
    var = (weight * var_gaussian).sum(-1) + (weight * exp_gaussian**2).sum(-1) - exp**2
    zeros = cov.new_zeros(1)
    assert torch.allclose(exp.imag, zeros, atol=1e-6)
    assert torch.allclose(var.imag, zeros, atol=1e-6)
    return exp.real, var.real


def photon_number_mean_var_cv(
    cov: torch.Tensor, mean: torch.Tensor, weight: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Get the expectation value and variance of the photon number for single-mode Gaussian (Bosonic) states."""
    if weight is None:
        return _photon_number_mean_var_gaussian(cov, mean)
    else:
        return _photon_number_mean_var_bosonic(cov, mean, weight)


def photon_number_mean_var_fock(
    state: torch.Tensor, nmode: int, cutoff: int, wires: list[int], den_mat: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Get photon-number expectation and variance for Fock state tensors.

    Each result has shape ``(batch, len(wires))``. Moments retain the state weight,
    and variance is computed as the second moment minus the squared first moment.
    """
    if den_mat:
        rho = state.reshape(-1, cutoff**nmode, cutoff**nmode)
        prob = torch.diagonal(rho, dim1=1, dim2=2).reshape([-1] + [cutoff] * nmode).real
    else:
        if state.ndim == nmode:
            state = state.unsqueeze(0)
        prob = abs(state) ** 2
    num_op = torch.arange(cutoff, device=state.device)
    num_exp_list = []
    var_list = []
    for i in wires:
        traced = [j + 1 for j in range(nmode) if j != i]
        p_i = prob.sum(traced) if traced else prob
        num_exp = (num_op * p_i).sum(dim=-1)  # (batch,)
        num2_exp = ((num_op**2) * p_i).sum(dim=-1)  # (batch,)
        var = num2_exp - num_exp**2
        num_exp_list.append(num_exp)
        var_list.append(var)
    return torch.stack(num_exp_list, dim=-1), torch.stack(var_list, dim=-1)


def _resolve_photon_moment_options(
    powers: Sequence[Sequence[int]] | torch.Tensor | None,
    normal_ordered: bool,
    centered: bool | None,
) -> bool:
    """Validate and resolve the ``centered`` flag for photon-number moments."""
    if normal_ordered and centered:
        raise ValueError('normal_ordered and centered cannot both be True')
    if centered is None:
        return powers is None and not normal_ordered
    return centered


def _stirling_second(max_order: int) -> list[list[int]]:
    """Return Stirling numbers of the second kind ``S[k][j]`` for ``0 <= j <= k <= max_order``."""
    table = [[0] * (k + 1) for k in range(max_order + 1)]
    table[0][0] = 1
    for k in range(1, max_order + 1):
        table[k][k] = 1
        for j in range(1, k):
            table[k][j] = j * table[k - 1][j] + table[k - 1][j - 1]
    return table


class _ZeroWeightCentered(torch.autograd.Function):
    """Handle the conical singularity of unnormalized centered moments of order >= 2 at ``weight == 0``.

    Forward returns ``0`` on zero-weight entries; forward-mode JVP evaluates the exact one-sided
    directional derivative along the tangent; reverse-mode backward returns ``NaN`` on active
    zero-weight entries instead of a bogus finite slope from replacing a zero denominator with ``1``.
    """

    @staticmethod
    def forward(
        y_regular: torch.Tensor,
        zero_mask: torch.Tensor,
        jvp_fn: Callable[..., torch.Tensor],
        weight: torch.Tensor,
        *args: torch.Tensor,
    ) -> torch.Tensor:
        mask = zero_mask.reshape([-1] + [1] * (y_regular.ndim - 1))
        return torch.where(mask, torch.zeros_like(y_regular), y_regular)

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
        y_regular, zero_mask, jvp_fn, weight, *args = inputs
        ctx.jvp_fn = jvp_fn
        ctx.nargs = len(args)
        ctx.save_for_backward(zero_mask, weight)
        ctx.save_for_forward(zero_mask, y_regular, weight, *args)

    @staticmethod
    def jvp(
        ctx: Any,
        dy_regular: torch.Tensor | None,
        _dmask: Any,
        _dfn: Any,
        dw: torch.Tensor | None,
        *dargs: torch.Tensor | None,
    ) -> torch.Tensor:
        zero_mask, y_regular, weight, *args = ctx.saved_tensors
        dy = torch.zeros_like(y_regular) if dy_regular is None else dy_regular
        if not bool(zero_mask.any()):
            return dy
        dw_val = torch.zeros_like(weight) if dw is None else dw
        dargs_val = tuple(torch.zeros_like(a) if da is None else da for a, da in zip(args, dargs, strict=True))
        dy_zero = ctx.jvp_fn(dw_val, *dargs_val)
        mask = zero_mask.reshape([-1] + [1] * (dy.ndim - 1))
        return torch.where(mask, dy_zero.to(dy.dtype), dy)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
        zero_mask, weight = ctx.saved_tensors
        if not bool(zero_mask.any()):
            return (grad_out, None, None, None, *([None] * ctx.nargs))
        mask = zero_mask.reshape([-1] + [1] * (grad_out.ndim - 1))
        active = mask & (grad_out != 0)
        nan = torch.full_like(grad_out, float('nan'))
        grad_y = torch.where(active, nan, grad_out)
        row_active = active.reshape(active.shape[0], -1).any(dim=-1)
        grad_w = torch.where(row_active, torch.full_like(weight, float('nan')), torch.zeros_like(weight))
        return (grad_y, None, None, grad_w, *([None] * ctx.nargs))


def _zero_dir_finalize(val_pos: torch.Tensor, dw: torch.Tensor, *dargs: torch.Tensor) -> torch.Tensor:
    """Resolve ``jvp`` on zero-weight rows: ``val_pos`` for ``dw > 0``, ``0`` for zero tangents, else ``NaN``."""
    shape = [-1] + [1] * (val_pos.ndim - 1)
    dw_pos = (dw > 0).reshape(shape)
    zero_tangent = dw == 0
    for da in dargs:
        # Tangents may carry only the batch axis, e.g. aggregated factorial moments of shape (batch,).
        zero_tangent = zero_tangent & (da.reshape(da.shape[0], -1) == 0).all(dim=-1)
    zero_t = zero_tangent.reshape(shape)
    nan = torch.full_like(val_pos, float('nan'))
    return torch.where(dw_pos, val_pos, torch.where(zero_t, torch.zeros_like(val_pos), nan))


def _zero_weight_centered_second(
    second: torch.Tensor, weight: torch.Tensor, raw: torch.Tensor, first: torch.Tensor
) -> torch.Tensor:
    r"""Apply :class:`_ZeroWeightCentered` to an unnormalized 2nd-order centered moment.

    ``raw`` and ``first`` are the unnormalized raw second moments :math:`R = \operatorname{Tr}(\rho\,\hat n_i\hat n_j)`
    and first moments :math:`F = \operatorname{Tr}(\rho\,\hat n_i)` of shapes ``(batch, K, K)`` and ``(batch, K)``,
    computed from the full state so that their tangents include every change of the state, not only of its
    weight :math:`W`. A physical state has :math:`\rho = 0` at zero weight, so :math:`R`, :math:`F` and
    :math:`W` all vanish there and the centered moment :math:`R - F F^T / W` has the right derivative
    :math:`dR - dF\,dF^T / dW` along a direction with :math:`dW > 0`.
    """
    zero_mask = weight == 0
    if not bool(zero_mask.any()):
        return second

    def jvp_fn(dw: torch.Tensor, draw: torch.Tensor, dfirst: torch.Tensor) -> torch.Tensor:
        safe_dw = torch.where(dw <= 0, torch.ones_like(dw), dw)
        val_pos = draw - dfirst.unsqueeze(-1) * (dfirst / safe_dw[:, None]).unsqueeze(-2)
        return _zero_dir_finalize(val_pos, dw, draw, dfirst)

    return _ZeroWeightCentered.apply(second, zero_mask, jvp_fn, weight, raw, first)


def _zero_weight_component_covariance(
    second: torch.Tensor, total: torch.Tensor, cov: torch.Tensor, mean: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """Differentiate the mixture covariance about the mean of the incoming direction.

    At zero state weight the directional mean is dF / dW. Centering each component there
    avoids subtracting squared bright means and excludes components with no contribution.
    The derivative of the center cancels because the centered first moment vanishes.
    """

    def jvp_fn(dw: torch.Tensor, dcov: torch.Tensor, dmean: torch.Tensor, dweight: torch.Tensor) -> torch.Tensor:
        dfirst = (dweight[..., None] * mean + weight[..., None] * dmean).sum(1).real
        center = dfirst / torch.where(dw > 0, dw, torch.ones_like(dw))[:, None]
        diff = mean - center[:, None, :]
        shifted = cov + diff.unsqueeze(-1) * diff.unsqueeze(-2)
        cross = dmean.unsqueeze(-1) * diff.unsqueeze(-2)
        derivative = dweight[..., None, None] * shifted + weight[..., None, None] * (
            dcov + cross + cross.transpose(-1, -2)
        )
        value = derivative.sum(1).real
        return _zero_dir_finalize(value, dw, dfirst, value)

    return _ZeroWeightCentered.apply(second, total == 0, jvp_fn, total, cov, mean, weight)


def _scale_by_int(tensor: torch.Tensor, coef: int) -> torch.Tensor:
    """Multiply a floating tensor by an arbitrary-precision integer without int64 or 0*inf overflow."""
    if coef == 0:
        return torch.zeros_like(tensor)
    if coef == 1:
        return tensor
    if abs(coef) <= torch.finfo(tensor.dtype).max:
        return tensor * float(coef)
    if not bool((tensor != 0).any()):
        return torch.zeros_like(tensor)
    return tensor * tensor.new_tensor(float(coef))


def _shifted_stirling_table(max_order: int, mean: torch.Tensor) -> list[list[torch.Tensor]]:
    """Return shifted Stirling coefficients ``C[k][j]`` with ``(n - mean)^k = sum_j C[k][j] n^{underline j}``."""
    table: list[list[torch.Tensor]] = [[torch.ones_like(mean)]]
    for k in range(1, max_order + 1):
        prev = table[k - 1]
        row: list[torch.Tensor] = []
        for j in range(k + 1):
            val = prev[j - 1] if j > 0 else None
            if j < k:
                term = (j - mean) * prev[j]
                val = term if val is None else val + term
            assert val is not None
            row.append(val)
        table.append(row)
    return table


def _required_factorial_orders(
    powers: list[tuple[int, ...]],
    *,
    normal_ordered: bool,
    centered: bool,
) -> list[tuple[int, ...]]:
    """Collect the unique normal-ordered factorial multi-indices needed for the requested powers."""
    if normal_ordered:
        return list(dict.fromkeys(powers))
    factorial_orders: dict[tuple[int, ...], None] = {}
    if centered:
        for row in powers:
            ranges = [range(c + 1) if c else (0,) for c in row]
            for sub in itertools.product(*ranges):
                factorial_orders[sub] = None
        return list(factorial_orders)
    for row in powers:
        ranges = [range(1, c + 1) if c else (0,) for c in row]
        for sub in itertools.product(*ranges):
            factorial_orders[sub] = None
    return list(factorial_orders)


def _combine_factorial_moments(
    factorial_map: dict[tuple[int, ...], torch.Tensor],
    powers: list[tuple[int, ...]],
    weight: torch.Tensor,
    *,
    normal_ordered: bool,
    centered: bool,
    normalize: bool,
) -> torch.Tensor:
    """Convert unnormalized normal-ordered factorial moments to requested raw, factorial, or centered moments."""
    if not bool(torch.isfinite(weight).all()):
        raise ValueError('Moments require a finite state weight')
    if normalize and bool((weight.real <= 0).any()):
        raise ValueError('Normalized moments require a positive state weight')
    weight_real = weight.real
    out_dtype = weight_real.dtype
    if normal_ordered:
        result = torch.stack([factorial_map[row].real for row in powers], dim=-1)
        return result / weight_real[:, None] if normalize else result

    acc_dtype = torch.float64 if weight_real.device.type != 'mps' else out_dtype
    w_acc = weight_real.to(acc_dtype)
    if not centered:
        max_order = max((max(row, default=0) for row in powers), default=0)
        stirling = _stirling_second(max_order)
        raw_values = []
        for row in powers:
            ranges = [range(1, c + 1) if c else (0,) for c in row]
            acc = None
            for sub in itertools.product(*ranges):
                coef = 1
                for c, j in zip(row, sub, strict=True):
                    if c:
                        coef *= stirling[c][j]
                term = _scale_by_int(factorial_map[sub].real.to(acc_dtype), coef)
                acc = term if acc is None else acc + term
            assert acc is not None
            raw_values.append(acc)
        result = torch.stack(raw_values, dim=-1)
        if normalize:
            result = result / w_acc[:, None]
        return result.to(out_dtype)

    nwire = len(powers[0])
    zero_mask = w_acc == 0

    def eval_centered_for_rows(
        w_in: torch.Tensor, f_vals: dict[tuple[int, ...], torch.Tensor], target_rows: list[tuple[int, ...]]
    ) -> torch.Tensor:
        safe_w = torch.where(w_in <= 0, torch.ones_like(w_in), w_in)
        tables: dict[int, list[list[torch.Tensor]]] = {}
        for i in range(nwire):
            max_i = max((row[i] for row in target_rows), default=0)
            if max_i > 0:
                unit = tuple(1 if j == i else 0 for j in range(nwire))
                mean_i = f_vals[unit] / safe_w
                tables[i] = _shifted_stirling_table(max_i, mean_i)
        cols = []
        for row in target_rows:
            ranges = [range(c + 1) if c else (0,) for c in row]
            acc = None
            for sub in itertools.product(*ranges):
                term = f_vals[sub]
                for i, (c, j) in enumerate(zip(row, sub, strict=True)):
                    if c:
                        term = term * tables[i][c][j]
                acc = term if acc is None else acc + term
            assert acc is not None
            cols.append(acc)
        return torch.stack(cols, dim=-1)

    f_acc = {order: val.real.to(acc_dtype) for order, val in factorial_map.items()}
    high_indices = [idx for idx, row in enumerate(powers) if sum(row) >= 2]
    high_rows = [powers[idx] for idx in high_indices]
    high_result: torch.Tensor | None = None
    if high_rows:
        high_raw = eval_centered_for_rows(w_acc, f_acc, high_rows)
        if not normalize and bool(zero_mask.any()):
            f_keys = list(f_acc)
            f_tensors = [f_acc[k] for k in f_keys]

            def jvp_high(dw: torch.Tensor, *df_tensors: torch.Tensor) -> torch.Tensor:
                df_map = dict(zip(f_keys, df_tensors, strict=True))
                val_pos = eval_centered_for_rows(dw, df_map, high_rows)
                return _zero_dir_finalize(val_pos, dw, *df_tensors)

            high_result = _ZeroWeightCentered.apply(high_raw, zero_mask, jvp_high, w_acc, *f_tensors)
        else:
            high_result = high_raw

    centered_values = []
    high_pos = 0
    for row in powers:
        deg = sum(row)
        if deg == 0:
            centered_values.append(w_acc)
        elif deg == 1:
            centered_values.append(torch.zeros_like(w_acc))
        else:
            assert high_result is not None
            centered_values.append(high_result[:, high_pos])
            high_pos += 1
    result = torch.stack(centered_values, dim=-1)
    if normalize:
        result = result / w_acc[:, None]
    return result.to(out_dtype)


def _gaussian_photon_number_moments_2nd(
    cov: torch.Tensor, mean: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(cov_n, g2_num, first)`` for reduced ``xxpp`` Gaussian components without vacuum cancellation."""
    nwire = cov.shape[-1] // 2
    scale = cov.new_full((), dqp.hbar / (4 * dqp.kappa**2))
    v = (cov / scale).to(mean.dtype)
    delta = v - torch.eye(2 * nwire, dtype=v.dtype, device=v.device)
    mu = mean.squeeze(-1) / scale.sqrt()
    dx = delta[..., :nwire, :nwire]
    dp = delta[..., nwire:, nwire:]
    dxp = delta[..., :nwire, nwire:]
    dpx = delta[..., nwire:, :nwire]
    mux = mu[..., :nwire]
    mup = mu[..., nwire:]
    first = 0.25 * (dx.diagonal(dim1=-2, dim2=-1) + dp.diagonal(dim1=-2, dim2=-1) + mux.square() + mup.square())
    frob_sq = dx.square() + dp.square() + dxp.square() + dpx.square()
    disp = (
        mux.unsqueeze(-1) * dx * mux.unsqueeze(-2)
        + mux.unsqueeze(-1) * dxp * mup.unsqueeze(-2)
        + mup.unsqueeze(-1) * dpx * mux.unsqueeze(-2)
        + mup.unsqueeze(-1) * dp * mup.unsqueeze(-2)
    )
    excess_corr = 0.125 * frob_sq + 0.25 * disp
    cov_n = excess_corr + first.diag_embed()
    g2_num = excess_corr + first.unsqueeze(-1) * first.unsqueeze(-2)
    return cov_n, g2_num, first


def _ladder_photon_number_moments_2nd(
    mat_a: torch.Tensor, vec_b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""Compute ``(cov_n, g2_num, first)`` from normal-ordered :math:`(\hat a^\dagger, \hat a)` parameters."""
    nwire = vec_b.shape[-1] // 2
    a_ss = mat_a[..., :nwire, :nwire]
    a_st = mat_a[..., :nwire, nwire:]
    a_ts = mat_a[..., nwire:, :nwire]
    a_tt = mat_a[..., nwire:, nwire:]
    b_s = vec_b[..., :nwire]
    b_t = vec_b[..., nwire:]
    first = a_st.diagonal(dim1=-2, dim2=-1) + b_s * b_t
    excess_corr = (
        a_ss * a_tt
        + a_st * a_ts
        + a_ss * (b_t.unsqueeze(-1) * b_t.unsqueeze(-2))
        + a_tt * (b_s.unsqueeze(-1) * b_s.unsqueeze(-2))
        + a_st * (b_t.unsqueeze(-1) * b_s.unsqueeze(-2))
        + a_ts * (b_s.unsqueeze(-1) * b_t.unsqueeze(-2))
    )
    cov_n = excess_corr + first.diag_embed()
    g2_num = excess_corr + first.unsqueeze(-1) * first.unsqueeze(-2)
    return cov_n, g2_num, first


def _gaussian_ladder_normal_params(cov: torch.Tensor, mean: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Build normal-ordered ladder generating parameters in :math:`(\hat a^\dagger, \hat a)` order."""
    nwire = cov.shape[-1] // 2
    scale = cov.new_full((), dqp.hbar / (4 * dqp.kappa**2))
    delta = cov / scale - torch.eye(2 * nwire, dtype=cov.dtype, device=cov.device)
    dx = delta[..., :nwire, :nwire]
    dp = delta[..., nwire:, nwire:]
    dxp = delta[..., :nwire, nwire:]
    dpx = delta[..., nwire:, :nwire]
    # Direct block expansion of (1/4) * Omega @ delta @ Omega^H avoids complex matmul on MPS.
    sum_xp = 0.25 * (dx + dp)
    diff_xp = 0.25 * (dx - dp)
    anti_xp = 0.25 * (dpx - dxp)
    sym_xp = 0.25 * (dpx + dxp)
    # Reorder from (a, a^\dagger) to (a^\dagger, a):
    #   mat_a = [[(a^\dagger, a^\dagger), (a^\dagger, a)], [(a, a^\dagger), (a, a)]].
    a_ss = torch.complex(diff_xp, -sym_xp)
    a_st = torch.complex(sum_xp, -anti_xp)
    a_ts = torch.complex(sum_xp, anti_xp)
    a_tt = torch.complex(diff_xp, sym_xp)
    mat_a = torch.cat([torch.cat([a_ss, a_st], dim=-1), torch.cat([a_ts, a_tt], dim=-1)], dim=-2)
    mu = mean.squeeze(-1) * (0.5 / scale.sqrt())
    mux = mu[..., :nwire]
    mup = mu[..., nwire:]
    # Holomorphic continuation: a^\dagger -> (mux - i mup) / 2sqrt(c), a -> (mux + i mup) / 2sqrt(c).
    if mu.is_complex():
        b_s = mux - 1j * mup
        b_t = mux + 1j * mup
    else:
        b_s = torch.complex(mux, -mup)
        b_t = torch.complex(mux, mup)
    vec_b = torch.cat([b_s, b_t], dim=-1)
    return mat_a, vec_b


def _gaussian_cumulant_photon_moments(
    mat_a: torch.Tensor,
    vec_b: torch.Tensor,
    powers: list[tuple[int, ...]],
    *,
    centered: bool,
    out_dtype: torch.dtype,
    weight: torch.Tensor | None = None,
    component_weight: torch.Tensor | None = None,
    normalize: bool = True,
) -> torch.Tensor:
    """Evaluate raw or centered Gaussian photon-number moments via cumulants without mean-power cancellation.

    With ``weight`` of shape ``(batch,)``, return the weighted moments. The recurrence is linear in the
    moments, so it starts from the weight instead of ``1`` and every product includes the weight at the
    accumulation precision. On MPS, scale the intermediate cumulants as well, since even a single
    thermal factorial cumulant can exceed float32 before entering the moment recurrence.

    With real or complex component weights of shape ``(batch, ncomb)``, the inputs have a flattened leading
    dimension. Subtract the common mean from each first cumulant and keep all higher cumulants.
    Take the real part only after summing the translated moments over components.
    """
    nwire = vec_b.shape[-1] // 2
    batch = mat_a.shape[0]
    acc_real = torch.float64 if mat_a.device.type != 'mps' else out_dtype
    acc_complex = torch.complex128 if acc_real == torch.float64 else torch.complex64
    grouped = component_weight is not None
    if grouped:
        coeff = component_weight.to(acc_complex)
        anchor = coeff.abs().argmax(1, keepdim=True)
        total = coeff.sum(1).real
        if not bool(torch.isfinite(total).all()):
            raise ValueError('Moments require a finite state weight')
        if normalize and bool((total <= 0).any()):
            raise ValueError('Normalized moments require a positive state weight')
        zero_mass = total == 0
        divisor = torch.where(zero_mass, torch.ones_like(total), total)
        base = coeff.reshape(-1)
    else:
        base = mat_a.real.new_ones(batch, dtype=acc_real) if weight is None else weight.to(acc_real).expand(batch)
    active = [i for i in range(nwire) if any(row[i] > 0 for row in powers)]
    if not active:
        if grouped:
            base = 1 + 0 * total if normalize else total
        return base.unsqueeze(-1).repeat(1, len(powers)).to(out_dtype)

    idx = active + [i + nwire for i in active]
    a_act = mat_a[..., idx, :][..., idx].to(acc_complex)
    b_act = vec_b[..., idx].to(acc_complex)
    nact = len(active)
    reduced_powers = [tuple(row[i] for i in active) for row in powers]

    needed: set[tuple[int, ...]] = set()
    for row in reduced_powers:
        for sub in itertools.product(*(range(c + 1) if c else (0,) for c in row)):
            needed.add(sub)
    ordered = sorted(needed, key=sum)
    zero = (0,) * nact

    # For a thermal mode P_k = k! nbar**k can exceed float32 before the weight enters.
    # Using A/4 and b/2 scales each order-k cumulant by 4**(-k).
    # The moment recurrence preserves this scaling because the degrees add.
    scaled = (weight is not None or grouped) and acc_real == torch.float32
    if scaled:
        a_act = a_act * 0.25
        b_act = b_act * 0.5
        # Keep the highest requested moment near its natural scale to avoid amplifying
        # reverse gradients. Cap the seed boost to leave room for lower moments.
        offset = min(16, max(map(sum, reduced_powers)))
        base = base * 4.0**offset

    a_col_s = [a_act[..., :, i + nact] for i in range(nact)]
    a_col_t = [a_act[..., :, i] for i in range(nact)]
    be_s = [b_act[..., i + nact] for i in range(nact)]
    be_t = [b_act[..., i] for i in range(nact)]

    eye = torch.eye(2 * nact, dtype=acc_complex, device=a_act.device).expand(batch, -1, -1)
    p_mat: dict[tuple[int, ...], torch.Tensor] = {zero: eye}
    fac_cum: dict[tuple[int, ...], torch.Tensor] = {}
    for r in ordered:
        deg = sum(r)
        if deg == 0:
            continue
        p_r = None
        disp_r = None
        for i, c in enumerate(r):
            if c:
                prev = r[:i] + (c - 1,) + r[i + 1 :]
                p_prev = p_mat[prev]
                # P_prev @ G_i has only columns i and i + nact nonzero; elementwise sum avoids complex matmul on MPS.
                col_i = (p_prev * a_col_s[i].unsqueeze(-2)).sum(-1)
                col_in = (p_prev * a_col_t[i].unsqueeze(-2)).sum(-1)
                term_p = p_prev.new_zeros(p_prev.shape)
                term_p[..., :, i] = c * col_i
                term_p[..., :, i + nact] = c * col_in
                p_r = term_p if p_r is None else p_r + term_p
                pb_i = (p_prev[..., i, :] * b_act).sum(-1)
                pb_in = (p_prev[..., i + nact, :] * b_act).sum(-1)
                term_d = (0.5 * c) * (be_s[i] * pb_i + be_t[i] * pb_in)
                disp_r = term_d if disp_r is None else disp_r + term_d
        assert p_r is not None and disp_r is not None
        p_mat[r] = p_r
        tr_r = p_r.diagonal(dim1=-2, dim2=-1).sum(-1) / (2 * deg)
        fac_cum[r] = tr_r + disp_r if grouped else (tr_r + disp_r).real

    max_ord = max((max(row, default=0) for row in reduced_powers), default=0)
    stirling = _stirling_second(max_ord)
    cum: dict[tuple[int, ...], torch.Tensor] = {}
    for r in ordered:
        deg = sum(r)
        if deg == 0:
            continue
        if centered and deg == 1:
            if grouped:
                # Only the first cumulant changes under translation. Use one real reference
                # so that equal component means cancel before multiplying by the weights.
                local = fac_cum[r].reshape_as(coeff)
                residual = local - local.real.gather(1, anchor)
                shift = (residual * coeff).sum(1).real / divisor
                cum[r] = (residual - shift[:, None]).reshape(-1)
            else:
                cum[r] = a_act.real.new_zeros(batch)
            continue
        ranges = [range(1, c + 1) if c else (0,) for c in r]
        acc = None
        for m in itertools.product(*ranges):
            coef = 1
            for c, j in zip(r, m, strict=True):
                if c:
                    coef *= stirling[c][j]
            # The factorial cumulant is scaled by its own degree, not the target degree.
            term = fac_cum[m] * (coef / 4 ** (deg - sum(m))) if scaled else _scale_by_int(fac_cum[m], coef)
            acc = term if acc is None else acc + term
        assert acc is not None
        cum[r] = acc

    def evaluate(
        cumulants: dict[tuple[int, ...], torch.Tensor],
        dbase: torch.Tensor | None = None,
        dcum: dict[tuple[int, ...], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Apply the moment recurrence or its product rule at a fixed center."""
        mom = {zero: base}
        dmom = {zero: dbase}
        for r in ordered:
            if sum(r) == 0:
                continue
            p = next(i for i, c in enumerate(r) if c)
            r_prime = r[:p] + (r[p] - 1,) + r[p + 1 :]
            ranges = [range(c + 1) if c else (0,) for c in r_prime]
            acc = None
            for q in itertools.product(*ranges):
                q_plus = q[:p] + (q[p] + 1,) + q[p + 1 :]
                if centered and not grouped and sum(q_plus) == 1:
                    continue
                rem = tuple(a - b for a, b in zip(r_prime, q, strict=True))
                coef = 1
                for a, b in zip(r_prime, q, strict=True):
                    if a:
                        coef *= math.comb(a, b)
                term = _scale_by_int(cumulants[q_plus] * mom[rem], coef)
                acc = term if acc is None else acc + term
                if dcum is not None:
                    product = dcum[q_plus] * mom[rem] + cumulants[q_plus] * dmom[rem]
                    dterm = _scale_by_int(product, coef)
                    dmom[r] = dmom[r] + dterm if r in dmom else dterm
            mom[r] = a_act.real.new_zeros(batch) if acc is None else acc

        values = mom if dcum is None else dmom
        result = torch.stack([values[row] for row in reduced_powers], dim=-1)
        if grouped:
            result = result.reshape(*coeff.shape, len(reduced_powers)).sum(1).real
        return result

    result = evaluate(cum)
    if grouped:
        if normalize:
            result = result / total[:, None]
        elif bool(zero_mass.any()) and any(sum(r) >= 2 for r in reduced_powers):
            # At zero the incident direction determines the center. Re-evaluate with the
            # derivative of the weighted first moment divided by the derivative of the mass.
            def jvp_fn(dw: torch.Tensor, dbase: torch.Tensor, *dk: torch.Tensor) -> torch.Tensor:
                dcum = dict(zip(cum, dk, strict=True))
                translated = cum.copy()
                direction = dbase.reshape_as(coeff)
                dmass = direction.sum(1).real
                direction_anchor = direction.abs().argmax(1, keepdim=True)
                denom = torch.where(dmass > 0, dmass, torch.ones_like(dmass))
                first = []
                for r, value in cum.items():
                    if sum(r) == 1:
                        local = value.reshape_as(coeff)
                        reference = local.real.gather(1, direction_anchor)
                        residual = local - reference
                        diff = dbase * residual.reshape(-1) + base * dcum[r]
                        mean = diff.reshape_as(coeff).sum(1).real / denom
                        translated[r] = (residual - mean[:, None]).reshape(-1)
                        first.append(mean)
                tangent = evaluate(translated, dbase, dcum)
                return _zero_dir_finalize(tangent, dw, *first, tangent)

            high = _ZeroWeightCentered.apply(result, zero_mass, jvp_fn, total, base, *cum.values())
            columns = [high[:, i] if sum(r) >= 2 else result[:, i] for i, r in enumerate(reduced_powers)]
            result = torch.stack(columns, -1)
        if any(sum(r) == 1 for r in reduced_powers):
            # The centered first moment is identically zero. Preserve its zero gradient.
            columns = [0 * result[:, i] if sum(r) == 1 else result[:, i] for i, r in enumerate(reduced_powers)]
            result = torch.stack(columns, -1)
    if scaled:
        result = result * torch.tensor(
            [4.0 ** (sum(row) - offset) for row in reduced_powers], device=result.device, dtype=result.dtype
        )
    return result.to(out_dtype)


def _component_centered_moments(
    mat_a: torch.Tensor,
    vec_b: torch.Tensor,
    coeff: torch.Tensor,
    powers: list[tuple[int, ...]],
    *,
    normalize: bool,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Translate every Gaussian term to the same center before summing its moments."""
    return _gaussian_cumulant_photon_moments(
        mat_a.flatten(0, 1),
        vec_b.flatten(0, 1),
        powers,
        centered=True,
        out_dtype=out_dtype,
        component_weight=coeff,
        normalize=normalize,
    )


def _single_gaussian_normalized_2nd(
    cov: torch.Tensor,
    g2: torch.Tensor,
    first: torch.Tensor,
    weight: torch.Tensor,
    normal_ordered: bool,
    centered: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalized 2nd-order moments of a single Gaussian component from its own moments.

    They do not depend on the weight of shape ``(batch,)``, which stays in the graph with an exact zero
    derivative. Dividing weighted moments by the weight instead leaves a rounding error in that derivative
    of order ``moment / weight``.
    """
    if normal_ordered:
        second = g2
    elif centered:
        second = cov
    else:
        second = g2 + first.diag_embed()
    zero = 0 * weight.to(first.dtype)
    return second + zero[:, None, None], first + zero[:, None]


def _weighted_photon_wick(
    mat_a: torch.Tensor,
    vec_b: torch.Tensor,
    paired: list[tuple[int, ...]],
    weight: torch.Tensor | None,
    *,
    normal_ordered: bool = True,
) -> torch.Tensor:
    """Compute weighted Wick moments without forming an unweighted high power."""
    # Each active mode contributes two nonzero entries, one for each ladder operator.
    joint = any(sum(c > 0 for c in row) > 2 for row in paired)
    if mat_a.device.type == 'mps' and len(paired) > 1 and len(paired[0]) > 2:
        # Single-mode factorial moments on different wires need independent seed boosts.
        # Keep the existing scale for the full tables used in the raw-moment transform.
        groups = {}
        for row in paired:
            active = tuple(i for i, count in enumerate(row[: len(row) // 2]) if count)
            if len(active) > 1:
                key = None
            elif normal_ordered and weight is not None:
                key = active
            else:
                key = ()
            groups.setdefault(key, []).append(row)
        if len(groups) > 1:
            columns = {}
            for group in groups.values():
                values = _weighted_photon_wick(mat_a, vec_b, group, weight, normal_ordered=normal_ordered)
                columns.update(zip(group, values.unbind(-1), strict=True))
            return torch.stack([columns[row] for row in paired], dim=-1)
    if weight is None and not joint:
        return _wick_moments(mat_a, vec_b, paired)
    # A joint product can be finite even when the moment of one mode alone overflows.
    if mat_a.device.type != 'mps':
        return _wick_moments(mat_a.to(torch.complex128), vec_b.to(torch.complex128), paired, weight=weight)
    degree = max(map(sum, paired))
    if not degree:
        return _wick_moments(mat_a, vec_b, paired, weight=weight)

    # A singleton costs one unit of degree, a covariance costs two. Estimate the growth
    # per variable, leaving 16 exponent bits of headroom in float32. Cap the seed boost at
    # 120 bits. These are range heuristics, not a guarantee for arbitrary orders.
    # The algebraic rescaling cancels identically, so only the shift estimator is detached.
    pair_bound = ((degree - 1) * mat_a.detach().abs().amax(-1)).sqrt()
    if joint and normal_ordered:
        # Sparse covariances can make the maximum pair contribution a large overestimate.
        # Leave up to 112 bits for pair growth without changing the scale of coherent states.
        pair_bound = torch.maximum(pair_bound.clamp_max(1), pair_bound * 2.0 ** (-112.0 / degree))
    bound = vec_b.detach().abs() + pair_bound
    log_bound = bound.clamp_min(2.0**-60).log2()
    # For S_ii = 2**(-shift_i), W_r(S A S, S b) = 2**(-r @ shift) W_r(A, b).
    orders = torch.tensor(paired, device=log_bound.device, dtype=log_bound.dtype)
    if joint:
        # Estimate the whole product so that bright and dim modes can offset one
        # another even when either mode alone would exceed the float32 range.
        logs = torch.where(bound > 0, log_bound, 0.0)
        growth = (logs.unsqueeze(-2) * orders).sum(-1)
        # Cap the restoration factor in both directions for direct factorial queries.
        if normal_ordered:
            growth = growth.abs()
        shift = logs * (112.0 / growth.amax(-1, keepdim=True).clamp_min(112.0))
    else:
        shift = (log_bound.abs() - 112.0 / degree).ceil().clamp(0, 120.0 / degree) * log_bound.sign()
        shift = torch.maximum(shift, -shift.amax(-1, keepdim=True).clamp_min(0))
    row_shift = (shift.unsqueeze(-2) * orders).sum(-1)
    if weight is not None:
        if joint:
            # Protect the bright product's adjoints without overflowing the seed or
            # underflowing the dimmest product's correction.
            available = -weight.detach().abs().clamp(2.0**-120, 1.0).log2()
            room = (112.0 + row_shift.amin(-1)).clamp_min(0)
            boost = torch.minimum(row_shift.amax(-1).clamp_min(0), torch.minimum(available, room))
        else:
            # Keep the original seed when separate orders include a dim mode.
            boost = torch.where(row_shift.amin(-1) < 0, 0.0, row_shift.amax(-1))
        weight = weight * torch.exp2(boost)
        row_shift = row_shift - boost.unsqueeze(-1)
    s = torch.exp2(-shift)
    values = _wick_moments(mat_a * s.unsqueeze(-1) * s.unsqueeze(-2), vec_b * s, paired, weight=weight)
    return values * torch.exp2(row_shift)


def _single_gaussian_moments(
    mat_a: torch.Tensor,
    vec_b: torch.Tensor,
    weight: torch.Tensor,
    powers: list[tuple[int, ...]],
    *,
    centered: bool,
    normal_ordered: bool,
    normalize: bool,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Moments of a single Gaussian component with real weight ``weight`` of shape ``(batch,)``.

    Unnormalized moments include the weight in the recurrence. Normalized moments do not depend
    on the weight, which stays in the graph with an exact zero derivative.
    """
    seed = None if normalize else weight
    if normal_ordered:
        paired = [row + row for row in powers]
        result = _weighted_photon_wick(mat_a, vec_b, paired, seed).real.to(out_dtype)
    else:
        result = _gaussian_cumulant_photon_moments(
            mat_a, vec_b, powers, centered=centered, out_dtype=out_dtype, weight=seed
        )
    if normalize:
        return result + 0 * weight.to(out_dtype).unsqueeze(-1)
    return result


def photon_number_moments_gaussian(
    cov: torch.Tensor,
    mean: torch.Tensor,
    wires: list[int],
    *,
    powers: list[tuple[int, ...]] | None = None,
    normal_ordered: bool = False,
    centered: bool | None = None,
    normalize: bool = True,
) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
    """Get 2nd-order or arbitrary higher-order photon-number moments for Gaussian states."""
    resolved_centered = _resolve_photon_moment_options(powers, normal_ordered, centered)
    if cov.ndim == 2:
        cov = cov.unsqueeze(0)
    if mean.ndim == 2:
        mean = mean.unsqueeze(0)
    batch = max(cov.shape[0], mean.shape[0])
    cov = cov.expand(batch, -1, -1)
    mean = mean.expand(batch, -1, -1)
    cov, mean = _gaussian_marginal([cov, mean], wires)
    if powers is None:
        cov_n, g2_num, first = _gaussian_photon_number_moments_2nd(cov, mean)
        if normal_ordered:
            return g2_num, first
        if resolved_centered:
            return cov_n, first
        return g2_num + first.diag_embed(), first
    mat_a, vec_b = _gaussian_ladder_normal_params(cov, mean)
    if not normal_ordered:
        return _gaussian_cumulant_photon_moments(mat_a, vec_b, powers, centered=resolved_centered, out_dtype=cov.dtype)
    paired = [row + row for row in powers]
    return _weighted_photon_wick(mat_a, vec_b, paired, None).real.to(cov.dtype)


def photon_number_moments_bosonic(
    cov: torch.Tensor,
    mean: torch.Tensor,
    weight: torch.Tensor,
    wires: list[int],
    *,
    powers: list[tuple[int, ...]] | None = None,
    normal_ordered: bool = False,
    centered: bool | None = None,
    normalize: bool = True,
) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
    """Get 2nd-order or arbitrary higher-order photon-number moments for Bosonic states.

    For a positive total weight, centered moments use the global mean to shift each component's
    first cumulant. A weighted Wick recurrence supplies factorial moments and the raw moments of
    mixtures. Signed or complex weights with near-zero total can still cause loss of precision.
    """
    resolved_centered = _resolve_photon_moment_options(powers, normal_ordered, centered)
    if cov.ndim == 3:
        cov = cov.unsqueeze(0)
    if mean.ndim == 3:
        mean = mean.unsqueeze(0)
    if weight.ndim == 1:
        weight = weight.unsqueeze(0)
    batch = max(cov.shape[0], mean.shape[0], weight.shape[0])
    ncomb = weight.shape[1]
    cov = cov.expand(batch, ncomb, -1, -1)
    mean = mean.expand(batch, ncomb, -1, -1)
    weight = weight.expand(batch, ncomb)
    cov, mean = _gaussian_marginal([cov, mean], wires)
    cov = cov.reshape(batch * ncomb, 2 * len(wires), 2 * len(wires))
    mean = mean.reshape(batch * ncomb, 2 * len(wires), 1)
    total_weight = weight.sum(-1).real
    if powers is None:
        if not bool(torch.isfinite(total_weight).all()):
            raise ValueError('Moments require a finite state weight')
        if normalize and bool((total_weight <= 0).any()):
            raise ValueError('Normalized moments require a positive state weight')
        cov_c, g2_c, first_c = _gaussian_photon_number_moments_2nd(cov, mean)
        if normalize and ncomb == 1:
            return _single_gaussian_normalized_2nd(
                cov_c.real, g2_c.real, first_c.real, total_weight, normal_ordered, resolved_centered
            )
        cov_c = cov_c.reshape(batch, ncomb, len(wires), len(wires))
        g2_c = g2_c.reshape(batch, ncomb, len(wires), len(wires))
        first_c = first_c.reshape(batch, ncomb, len(wires))
        first = (first_c * weight[..., None]).sum(1).real
        if normal_ordered:
            second = (g2_c * weight[..., None, None]).sum(1).real
        elif resolved_centered and ncomb == 1:
            # A single Gaussian component has no conical singularity at zero weight: its unnormalized
            # covariance is the weight times the component covariance, which is linear in the weight.
            second = (cov_c * weight[..., None, None]).sum(1).real
        elif resolved_centered:
            denom = torch.where(total_weight == 0, torch.ones_like(total_weight), total_weight)
            mean_norm = first / denom[:, None]
            diff = first_c - mean_norm[:, None, :]
            second = ((cov_c + diff.unsqueeze(-1) * diff.unsqueeze(-2)) * weight[..., None, None]).sum(1).real
            if not normalize and bool((total_weight == 0).any()):
                second = _zero_weight_component_covariance(second, total_weight, cov_c, first_c, weight)
        else:
            raw_c = g2_c + first_c.diag_embed()
            second = (raw_c * weight[..., None, None]).sum(1).real
        if normalize:
            second = second / total_weight[:, None, None]
            first = first / total_weight[:, None]
        return second, first
    out_dtype = cov.dtype
    real_component = not (weight.is_complex() and bool(weight.imag.any())) and not (
        mean.is_complex() and bool(mean.imag.any())
    )
    if ncomb == 1 and real_component:
        # A single real Gaussian component: the cumulant recurrence avoids combining factorial moments
        # of order mean**k, which cancel catastrophically for raw and centered moments of bright states.
        if not bool(torch.isfinite(total_weight).all()):
            raise ValueError('Moments require a finite state weight')
        if normalize and bool((total_weight <= 0).any()):
            raise ValueError('Normalized moments require a positive state weight')
        mat_a, vec_b = _gaussian_ladder_normal_params(cov, mean.real if mean.is_complex() else mean)
        return _single_gaussian_moments(
            mat_a,
            vec_b,
            total_weight,
            powers,
            centered=resolved_centered,
            normal_ordered=normal_ordered,
            normalize=normalize,
            out_dtype=out_dtype,
        )
    mat_a, vec_b = _gaussian_ladder_normal_params(cov, mean)
    if resolved_centered:
        return _component_centered_moments(
            mat_a.unflatten(0, (batch, ncomb)),
            vec_b.unflatten(0, (batch, ncomb)),
            weight,
            powers,
            normalize=normalize,
            out_dtype=out_dtype,
        )
    factorial_orders = _required_factorial_orders(powers, normal_ordered=normal_ordered, centered=False)
    acc_real = torch.float64 if cov.device.type != 'mps' else out_dtype
    weight_e = (
        weight.to(acc_real)
        if not weight.is_complex()
        else weight.to(torch.complex128 if acc_real == torch.float64 else torch.complex64)
    )
    paired = [order + order for order in factorial_orders]
    vals = _weighted_photon_wick(mat_a, vec_b, paired, weight_e.reshape(-1), normal_ordered=normal_ordered)
    weighted = vals.reshape(batch, ncomb, len(factorial_orders)).sum(1)
    fmap = {order: weighted[..., idx] for idx, order in enumerate(factorial_orders)}
    return _combine_factorial_moments(
        fmap,
        powers,
        weight_e.sum(-1).real,
        normal_ordered=normal_ordered,
        centered=False,
        normalize=normalize,
    ).to(out_dtype)


class _ReverseGradMask(torch.autograd.Function):
    """Pass tangents through and drop only out-of-range reverse gradients at zero entries."""

    generate_vmap_rule = True

    @staticmethod
    def forward(prob: torch.Tensor, limit: float) -> torch.Tensor:
        return prob.view_as(prob)

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
        prob, limit = inputs
        ctx.limit = limit
        ctx.save_for_backward(prob == 0)

    @staticmethod
    def jvp(ctx: Any, dprob: torch.Tensor, _dlimit: Any) -> torch.Tensor:
        return dprob.view_as(dprob)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        (zero,) = ctx.saved_tensors
        return grad.masked_fill(zero & (grad.abs() > ctx.limit), 0), None


def _fock_level_terms(
    prob: torch.Tensor, base: torch.Tensor, k: int, *, falling: bool, max_base: float
) -> torch.Tensor:
    """Return ``prob * base**k``, or ``prob`` times the falling factorial of ``base``, for every Fock level.

    The factor is applied to ``prob`` in chunks, each representable in the dtype of ``prob`` given
    ``|base| <= max_base``, so for ``|base| >= 1`` every intermediate is bounded by the final term and only
    overflows if the term does. Falling factorials drop the levels ``base < k`` first, whose factor is
    zero. Forward-mode tangents of ``prob`` go through the same products, so a zero probability keeps a
    finite directional derivative whenever it is representable.
    """
    enough = base >= k if falling else None
    # Each chunk of ``step`` factors has magnitude at most ``max_base**step``, which fits the dtype. Chunks are
    # built on ``base`` alone and applied to ``prob`` one at a time; usually a single chunk suffices.
    log_max = math.log(torch.finfo(prob.dtype).max)
    step = k if max_base <= 1 else max(1, min(k, int(log_max / math.log(max_base))))
    if falling:
        # Levels n < k have a zero factor. Every chunk is zero there, computed from the base k instead of n so
        # that no chunk overflows, and the backward of these levels never multiplies an overflow by zero.
        safe_base = torch.where(enough, base, torch.full_like(base, float(k)))
        terms = prob
        for start in range(0, k, step):
            chunk = safe_base - start
            for m in range(start + 1, min(start + step, k)):
                chunk = chunk * (safe_base - m)
            terms = terms * torch.where(enough, chunk, torch.zeros_like(chunk))
    else:
        terms = prob
        for start in range(0, k, step):
            terms = terms * base ** min(step, k - start)
            # For centered powers the base also needs a gradient. An infinite incoming
            # gradient times a zero term would contaminate the mean of the entire batch row.
            if base.requires_grad and start + step < k:
                terms = _ReverseGradMask.apply(terms, torch.finfo(prob.dtype).max)
    return terms


def photon_number_moments_fock(
    state: torch.Tensor,
    nmode: int,
    cutoff: int,
    wires: list[int],
    den_mat: bool = False,
    *,
    powers: list[tuple[int, ...]] | None = None,
    normal_ordered: bool = False,
    centered: bool | None = None,
    normalize: bool = True,
) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
    """Get 2nd-order or arbitrary higher-order photon-number moments from Fock state tensors."""
    resolved_centered = _resolve_photon_moment_options(powers, normal_ordered, centered)
    if den_mat:
        rho = state.reshape(-1, cutoff**nmode, cutoff**nmode)
        prob = torch.diagonal(rho, dim1=1, dim2=2).reshape([-1] + [cutoff] * nmode).real
    else:
        if state.ndim == nmode:
            state = state.unsqueeze(0)
        prob = state.real.square() + state.imag.square() if state.is_complex() else state.square()
    unselected = [i + 1 for i in range(nmode) if i not in wires]
    if unselected:
        prob = prob.sum(dim=unselected)
    kept = [i for i in range(nmode) if i in wires]
    perm = [0] + [kept.index(w) + 1 for w in wires]
    prob = prob.permute(perm)
    nwire = len(wires)
    weight = prob.flatten(1).sum(-1)
    if not bool(torch.isfinite(weight).all()):
        raise ValueError('Moments require a finite state weight')
    if normalize and bool((weight <= 0).any()):
        raise ValueError('Normalized moments require a positive state weight')
    out_dtype = prob.dtype
    acc_dtype = torch.float64 if prob.device.type != 'mps' else out_dtype
    num = torch.arange(cutoff, dtype=out_dtype, device=prob.device)

    def marginal(active: list[int]) -> torch.Tensor:
        traced = [axis + 1 for axis in range(nwire) if axis not in active]
        return prob.sum(dim=traced) if traced else prob

    if powers is None:
        first = torch.stack([(marginal([i]) * num).sum(-1) for i in range(nwire)], dim=-1)
        second = prob.new_zeros(prob.shape[0], nwire, nwire)
        if normal_ordered:
            num_fac2 = num * (num - 1)
            for i in range(nwire):
                second[:, i, i] = (marginal([i]) * num_fac2).sum(-1)
                for j in range(i + 1, nwire):
                    val = (marginal([i, j]) * (num[:, None] * num[None, :])).sum(dim=(-2, -1))
                    second[:, i, j] = val
                    second[:, j, i] = val
        elif resolved_centered:

            def eval_fock_cov(w_in: torch.Tensor, p_in: torch.Tensor) -> torch.Tensor:
                safe_w = torch.where(w_in <= 0, torch.ones_like(w_in), w_in)

                def marg_in(active: list[int]) -> torch.Tensor:
                    traced = [axis + 1 for axis in range(nwire) if axis not in active]
                    return p_in.sum(dim=traced) if traced else p_in

                f_in = torch.stack([(marg_in([i]) * num).sum(-1) for i in range(nwire)], dim=-1)
                m_in = f_in / safe_w[:, None]
                diffs = [num[None, :] - m_in[:, i : i + 1] for i in range(nwire)]
                out = p_in.new_zeros(p_in.shape[0], nwire, nwire)
                for i in range(nwire):
                    out[:, i, i] = (marg_in([i]) * diffs[i].square()).sum(-1)
                    for j in range(i + 1, nwire):
                        val = (marg_in([i, j]) * (diffs[i][:, :, None] * diffs[j][:, None, :])).sum(dim=(-2, -1))
                        out[:, i, j] = val
                        out[:, j, i] = val
                return out

            second = eval_fock_cov(weight, prob)
            zero_mask = weight == 0
            if not normalize and bool(zero_mask.any()):

                def jvp_fock_cov(dw: torch.Tensor, dprob: torch.Tensor) -> torch.Tensor:
                    return _zero_dir_finalize(eval_fock_cov(dw, dprob), dw, dprob)

                second = _ZeroWeightCentered.apply(second, zero_mask, jvp_fock_cov, weight, prob)
        else:
            num_sq = num.square()
            for i in range(nwire):
                second[:, i, i] = (marginal([i]) * num_sq).sum(-1)
                for j in range(i + 1, nwire):
                    val = (marginal([i, j]) * (num[:, None] * num[None, :])).sum(dim=(-2, -1))
                    second[:, i, j] = val
                    second[:, j, i] = val
        if normalize:
            second = second / weight[:, None, None]
            first = first / weight[:, None]
        return second, first

    num_acc = torch.arange(cutoff, dtype=acc_dtype, device=prob.device)

    def eval_fock_powers(w_in: torch.Tensor, p_in: torch.Tensor, target_rows: list[tuple[int, ...]]) -> torch.Tensor:
        p_acc = p_in.to(acc_dtype)
        # Check the accumulated gradient just before it flows back to the probability dtype.
        # Upstream scaling can make even a very large joint factor representable.
        if p_acc.requires_grad:
            p_acc = _ReverseGradMask.apply(p_acc, torch.finfo(out_dtype).max)
        w_acc = w_in.to(acc_dtype)
        safe_w = torch.where(w_acc <= 0, torch.ones_like(w_acc), w_acc)

        def marg_acc(active: list[int]) -> torch.Tensor:
            traced = [axis + 1 for axis in range(nwire) if axis not in active]
            return p_acc.sum(dim=traced) if traced else p_acc

        means_acc = (
            torch.stack([(marg_acc([i]) * num_acc).sum(-1) for i in range(nwire)], dim=-1) / safe_w[:, None]
            if resolved_centered
            else None
        )
        cols = []
        for row in target_rows:
            active = [i for i, k in enumerate(row) if k > 0]
            if not active:
                cols.append(w_acc)
                continue
            if resolved_centered and sum(row) == 1:
                cols.append(torch.zeros_like(w_acc))
                continue
            # Reduce one wire at a time from the last axis. Every Fock level takes part, so terms
            # whose current value is zero (or whose partial sums cancel) still carry gradients.
            p_act = marg_acc(active)
            for wire in reversed(active):
                shape = [1] * (p_act.ndim - 1) + [cutoff]
                if resolved_centered:
                    assert means_acc is not None
                    shape[0] = p_act.shape[0]
                    base = (num_acc[None, :] - means_acc[:, wire : wire + 1]).reshape(shape)
                else:
                    base = num_acc.reshape(shape)
                # |n - mean| <= cutoff - 1 for physical probabilities, as for raw and factorial moments.
                terms = _fock_level_terms(p_act, base, row[wire], falling=normal_ordered, max_base=cutoff - 1)
                p_act = terms.sum(dim=-1)
            cols.append(p_act)
        return torch.stack(cols, dim=-1)

    zero_mask = weight == 0
    if resolved_centered and not normalize and bool(zero_mask.any()):
        high_indices = [idx for idx, row in enumerate(powers) if sum(row) >= 2]
        high_rows = [powers[idx] for idx in high_indices]
        high_result: torch.Tensor | None = None
        if high_rows:
            high_raw = eval_fock_powers(weight, prob, high_rows)

            def jvp_fock_high(dw: torch.Tensor, dprob: torch.Tensor) -> torch.Tensor:
                return _zero_dir_finalize(eval_fock_powers(dw, dprob, high_rows), dw, dprob)

            high_result = _ZeroWeightCentered.apply(high_raw, zero_mask, jvp_fock_high, weight, prob)
        cols_out = []
        high_pos = 0
        for row in powers:
            deg = sum(row)
            if deg == 0:
                cols_out.append(weight.to(acc_dtype))
            elif deg == 1:
                cols_out.append(torch.zeros_like(weight, dtype=acc_dtype))
            else:
                assert high_result is not None
                cols_out.append(high_result[:, high_pos])
                high_pos += 1
        return torch.stack(cols_out, dim=-1).to(out_dtype)

    result = eval_fock_powers(weight, prob, powers)
    if normalize:
        result = result / weight.to(acc_dtype)[:, None]
    return result.to(out_dtype)


def _fock_annihilation_means(
    state: torch.Tensor, nmode: int, cutoff: int, wires: list[int], den_mat: bool
) -> torch.Tensor:
    """Read the unnormalized annihilation mean from adjacent number coherences on each wire."""
    factor = torch.arange(1, cutoff, device=state.device, dtype=state.real.dtype).sqrt()
    mean = []
    if den_mat:
        state = state.reshape(-1, cutoff**nmode, cutoff**nmode)
        for wire in wires:
            trace_lst = [i for i in range(nmode) if i != wire]
            reduced_dm = partial_trace(state, nmode, trace_lst, cutoff)  # (batch, cutoff, cutoff)
            reduced_dm = reduced_dm.reshape(-1, cutoff, cutoff)
            off_diag = reduced_dm.diagonal(offset=-1, dim1=1, dim2=2)  # rho_{n+1, n}
            term = factor * off_diag
            mean.append(term.sum(dim=1))
    else:
        factor = factor.view([1, -1] + [1] * (nmode - 1))
        for wire in wires:
            pm_shape = list(range(1, nmode + 1))
            pm_shape.remove(wire + 1)
            pm_shape = [0] + [wire + 1] + pm_shape
            state_i = state.permute(pm_shape)
            cn = state_i[:, :-1, ...]  # n
            cn1 = state_i[:, 1:, ...]  # n+1
            term = factor * (cn.conj() * cn1)
            mean.append(term.sum(dim=tuple(range(1, nmode + 1))))
    return torch.stack(mean, dim=-1)


def _fock_state_weight(state: torch.Tensor, nmode: int, cutoff: int, den_mat: bool) -> torch.Tensor:
    """Return the retained trace or squared norm in each Fock batch entry."""
    if den_mat:
        return state.reshape(-1, cutoff**nmode, cutoff**nmode).diagonal(dim1=-2, dim2=-1).sum(-1).real
    return state.reshape(-1, cutoff**nmode).abs().square().sum(-1)


def quadrature_mean_fock(
    state: torch.Tensor,
    nmode: int,
    cutoff: int,
    wires: list[int],
    den_mat: bool = False,
    *,
    phi: Any = None,
    normalize: bool = False,
) -> torch.Tensor:
    """Get the rotated quadrature expectation for Fock state tensors.

    ``phi`` is shared or gives one angle per selected mode, with zero as the default.
    Only adjacent Fock coherences contribute, so no state rotation is needed.
    The result has shape ``(batch, len(wires), 1)``. Set ``normalize=True`` to divide by the state weight.
    """
    state = state.reshape([-1] + [cutoff] * nmode * (2 if den_mat else 1))
    first = _quadrature_mean_ladder(_fock_annihilation_means(state, nmode, cutoff, wires, den_mat), phi)
    if normalize:
        first = first / _moment_weight(_fock_state_weight(state, nmode, cutoff, den_mat), normalize=True)
    return first


def takagi(a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Tagaki decomposition for a symmetric complex matrix.

    See https://math.stackexchange.com/questions/2026110/
    """
    size = a.size()[0]
    a_2 = torch.block_diag(-a.real, a.real)
    if torch.is_complex(a):
        a_2[:size, size:] = a.imag
        a_2[size:, :size] = a.imag
    s, u = torch.linalg.eigh(a_2)
    diag = s[size:]  # s already sorted
    v = u[:, size:][size:] + 1j * u[:, size:][:size]
    if is_unitary(v):
        return v, diag
    else:  # consider degeneracy case
        idx_zero = torch.where(abs(s) < 1e-5)[0]
        idx_max = max(idx_zero) + 1
        temp = abs(u[:size, idx_max:]) ** 2 + abs(u[size:, idx_max:]) ** 2
        sum_rhalf = temp.sum(1)
        idx_lt_1 = torch.where(abs(sum_rhalf - 1) > 1e-6)[0]
        r = size - (2 * size - idx_max)
        # find the correct combination
        for i in itertools.combinations(idx_zero, r):
            u_temp = u[:, list(i)]
            temp2 = abs(u_temp[idx_lt_1]) ** 2 + abs(u_temp[idx_lt_1 + size]) ** 2
            sum_lhalf = temp2.sum(1)
            sum_total = sum_lhalf + sum_rhalf[idx_lt_1]
            if torch.allclose(sum_total, torch.ones(len(idx_lt_1), dtype=sum_total.dtype, device=sum_total.device)):
                u_half = torch.cat([u[:, list(i)], u[:, idx_max:]], dim=1)
                v = u_half[size:] + 1j * u_half[:size]
                if is_unitary(v):
                    return v, diag


def sqrtm_herm(mat: torch.Tensor) -> torch.Tensor:
    """Compute the positive matrix square root of a Hermitian matrix using eigenvalue decomposition."""
    lambd, mat_q = torch.linalg.eigh(mat)
    return mat_q @ lambd.sqrt().diag_embed().to(mat_q.dtype) @ mat_q.mH


def schur_anti_symm_even(mat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Schur decomposition for a real antisymmetric and even-dimensional matrix.

    This function decomposes a real antisymmetric matrix :math:`A` into the form :math:`A = O T O^T`,
    where :math:`O` is an orthogonal matrix and :math:`T` is a block-diagonal matrix
    with :math:`2 \times 2` antisymmetric blocks.
    """
    assert torch.allclose(mat, -mat.mT, rtol=1e-5, atol=1e-5)
    n = len(mat)
    hermitian = mat * -1j
    lambd, u = torch.linalg.eigh(hermitian)
    mat_t = torch.zeros_like(mat)
    idx1 = torch.arange(0, n, 2, device=mat.device)
    idx2 = torch.arange(1, n, 2, device=mat.device)
    # positive value is above the diagonal and in ascending order
    mat_t[idx1, idx2] = lambd[n // 2 :]
    mat_t[idx2, idx1] = -lambd[n // 2 :]
    mat_o = torch.zeros_like(mat)
    mat_o[:, ::2] = u[:, n // 2 :].real
    mat_o[:, 1::2] = u[:, n // 2 :].imag
    norm = torch.linalg.vector_norm(mat_o, dim=0, keepdim=True)
    mat_o = mat_o / norm
    return mat_t, mat_o


def williamson(cov: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Williamson decomposition.

    This function decomposes a real symmetric and even-dimensional positive definite matrix :math:`V`
    into the form :math:`V = S D S^T`, where :math:`S` is a symplectic matrix and
    :math:`D` is a diagonal matrix with the symplectic eigenvalues.

    See https://arxiv.org/pdf/2403.04596 Section VII.
    """
    assert torch.allclose(cov, cov.mT, rtol=1e-5, atol=1e-5)
    nmode = cov.shape[-1] // 2
    omega = cov.new_ones(nmode)
    omega = torch.cat([-omega, omega]).diag_embed()
    omega = omega.reshape(2, nmode, 2 * nmode).flip(0).reshape(2 * nmode, 2 * nmode)  # symplectic form
    vals = torch.linalg.eigvalsh(cov)
    assert torch.all(vals > 0), 'Matrix must be positive definite.'
    cov_sqrt = sqrtm_herm(cov)
    cov_sqrt_inv = cov_sqrt.inverse()
    psi = cov_sqrt_inv @ omega @ cov_sqrt_inv  # antisymmetric
    mat_t, o_tilde = schur_anti_symm_even(psi)
    idx_perm = torch.arange(2 * nmode, device=cov.device).reshape(nmode, 2).T.flatten()
    mat_t_xxpp = mat_t[:, idx_perm][idx_perm]
    mat_o = o_tilde[:, idx_perm]
    idx = torch.arange(nmode, device=cov.device)
    phi = mat_t_xxpp[idx, idx + nmode]
    phi2 = torch.cat([phi, phi])
    diag = (1 / phi2).diag_embed()
    mat_s = cov_sqrt @ mat_o @ phi2.sqrt().diag_embed()
    return diag, mat_s


def measure_fock_tensor(
    state: torch.Tensor,
    shots: int = 1024,
    with_prob: bool = False,
    wires: int | list[int] | None = None,
    block_size: int = 2**24,
) -> dict | list[dict]:
    r"""Measure the batched Fock state tensors.

    Args:
        state: The quantum state to measure. It should be a tensor of shape
            :math:`(\text{batch}, \text{cutoff}, ..., \text{cutoff})`.
        shots: The number of times to sample from the quantum state. Default: 1024
        with_prob: A flag that indicates whether to return the probabilities along with the number of occurrences.
            Default: ``False``
        wires: The wires to measure. It can be an integer or a list of integers specifying
            the indices of the wires. Default: ``None`` (which means all wires are measured)
        block_size: The block size for sampling. Default: 2**24
    """
    from .state import FockState

    shape = state.shape
    batch = shape[0]
    cutoff = shape[-1]
    nmode = len(shape) - 1
    if wires is not None:
        if isinstance(wires, int):
            wires = [wires]
        assert isinstance(wires, list)
        wires = sorted(wires)
        pm_shape = list(range(nmode))
        for w in wires:
            pm_shape.remove(w)
        pm_shape = wires + pm_shape
    nwires = len(wires) if wires else nmode
    results_tot = []
    for i in range(batch):
        probs = torch.abs(state[i]) ** 2
        if wires is not None:
            probs = probs.permute(pm_shape).reshape([cutoff] * nwires + [-1]).sum(-1)
        probs = probs.reshape(-1)
        # Perform block sampling to reduce memory consumption
        samples = Counter(block_sample(probs, shots, block_size))
        results = {FockState(decimal_to_list(key, cutoff, nwires)): value for key, value in samples.items()}
        if with_prob:
            for k in results:
                index = list_to_decimal(k.state, cutoff)
                results[k] = results[k], probs[index]
        results_tot.append(results)
    if batch == 1:
        return results_tot[0]
    else:
        return results_tot


def sample_homodyne_fock(
    state: torch.Tensor,
    wire: int,
    nmode: int,
    cutoff: int,
    shots: int = 1,
    den_mat: bool = False,
    x_range: float = 15,
    nbin: int = 100000,
) -> torch.Tensor:
    r"""Get the samples of homodyne measurement for batched Fock state tensors on one mode.

    See https://arxiv.org/pdf/quant-ph/0511044v2 Eq.(26) and Eq.(43)-(44) for Fock
    wavefunctions and quadrature probabilities. The recurrence uses
    https://dlmf.nist.gov/18.9.E1 Eq.(18.9.1) and Table 18.9.1, rescaled by
    :math:`e^{-y^2/2}/\sqrt{2^n n!}`, with :math:`y=\sqrt{2\kappa^2/\hbar}\,x`.
    Common normalization constants cancel in the discrete sampling weights.
    """
    coef = 2 * dqp.kappa**2 / dqp.hbar
    reduced_dm = _fock_conditional_blocks(state, nmode, cutoff, [], [wire], den_mat)
    xs = torch.linspace(-x_range, x_range, nbin, dtype=state.real.dtype, device=state.device)  # (nbin)
    scaled_x = coef**0.5 * xs
    # Normalized Hermite functions include the Gaussian envelope, avoiding large H_n and n!.
    functions = [torch.exp(-scaled_x.square() / 2)]
    for n in range(1, cutoff):
        value = math.sqrt(2 / n) * scaled_x * functions[-1]
        if n > 1:
            value = value - math.sqrt((n - 1) / n) * functions[-2]
        functions.append(value)
    h_vals = torch.stack(functions).to(reduced_dm.dtype)
    probs = torch.einsum('...ij,ix,jx->...x', reduced_dm, h_vals, h_vals).real.reshape(-1, nbin)
    probs = abs(probs).contiguous()
    probs[probs < 1e-10] = 0
    indices = torch.multinomial(probs.reshape(-1, nbin), num_samples=shots, replacement=True)  # (batch, shots)
    samples = xs[indices]
    return samples.unsqueeze(-1)  # (batch, shots, 1)


def sample_reject_bosonic(
    cov: torch.Tensor, mean: torch.Tensor, weight: torch.Tensor, cov_m: torch.Tensor, shots: int
) -> torch.Tensor:
    """Get the samples of the Bosonic states via rejection sampling.

    The covariance and mean may describe a marginal over selected quadratures.
    See https://arxiv.org/abs/2103.05530 Algorithm 1 in Section VI B
    """
    if cov.ndim == 3:
        cov = cov.unsqueeze(0)
    if mean.ndim == 3:
        mean = mean.unsqueeze(0)
    if weight.ndim == 1:
        weight = weight.unsqueeze(0)
    assert cov.ndim == mean.ndim == 4
    assert weight.ndim == 2
    batch = cov.shape[0]
    rst = [cov.new_empty(0)] * batch
    batches = list(range(batch))
    count_shots = [0] * batch
    shots_tmp = shots
    mask = (weight.real > 0) | (abs(weight.imag) > 1e-8) | (abs(mean.imag) > 1e-8).any(-2).squeeze(-1)
    exp_real = torch.exp(mean.imag.mT @ torch.linalg.solve(cov_m + cov, mean.imag) / 2).squeeze(-2, -1)
    c_tilde = mask * abs(weight) * exp_real
    while len(batches) > 0:
        cov_rest = cov[batches]
        mean_rest = mean[batches]
        cov_t = cov_m + cov_rest
        m0 = torch.multinomial(c_tilde[batches], 1).reshape(-1)  # (batch)
        cov_m0 = cov[batches, m0]
        mean_m0 = mean[batches, m0].squeeze(-1).real
        dist_g = MultivariateNormal(mean_rest.squeeze(-1).real, cov_t)  # (batch, ncomb, nquad)
        r0 = MultivariateNormal(mean_m0, cov_m + cov_m0).sample([shots_tmp])  # (shots, batch, nquad)
        prob_g = dist_g.log_prob(r0.unsqueeze(-2)).exp()  # (shots, batch, ncomb, nquad) -> (shots, batch, ncomb)
        g_r0 = (c_tilde[batches] * prob_g).sum(-1)  # (shots, batch)
        y0 = torch.rand_like(g_r0) * g_r0
        rm = r0.unsqueeze(-1).unsqueeze(-3)  # (shots, batch, nquad) -> (shots, batch, 1, nquad, 1)
        # (shots, batch, ncomb)
        exp_imag = torch.exp((rm - mean_rest.real).mT @ torch.linalg.solve(cov_t, mean_rest.imag) * 1j).squeeze()
        # Eq.(70-71)
        p_r0 = (weight[batches] * exp_real[batches] * prob_g * exp_imag).sum(-1)  # (shots, batch)
        assert torch.allclose(p_r0.imag, p_r0.imag.new_zeros(1))
        idx_shots, idx_batch = torch.where(y0 <= p_r0.real)
        batches_done = []
        for i in range(len(batches)):
            idx = batches[i]
            rst[idx] = torch.cat([rst[idx], r0[idx_shots[idx_batch == i], i]])  # (shots, nquad)
            count_shots[idx] = len(rst[idx])
            if count_shots[idx] >= shots:
                batches_done.append(idx)
                rst[idx] = rst[idx][:shots]
        for i in batches_done:
            batches.remove(i)
        shots_tmp = shots - min(count_shots)
    return torch.stack(rst)  # (batch, shots, nquad)


def align_shape(cov: torch.Tensor, mean: torch.Tensor, weight: torch.Tensor) -> list[torch.Tensor]:
    """Align the shape for Bosonic state."""
    ncomb = weight.shape[-1]
    if cov.ndim == mean.ndim == 4 and weight.ndim == 2:
        if cov.shape[1] == 1:
            cov = cov.expand(-1, ncomb, -1, -1)
        if mean.shape[1] == 1:
            mean = mean.expand(-1, ncomb, -1, -1)
        if weight.shape[0] == 1:
            weight = weight.expand(cov.shape[0], -1)
    elif cov.ndim == mean.ndim == 3 and weight.ndim == 1:
        if cov.shape[0] == 1:
            cov = cov.expand(ncomb, -1, -1)
        if mean.shape[0] == 1:
            mean = mean.expand(ncomb, -1, -1)
    return [cov, mean, weight]


def fock_to_wigner(
    state: torch.Tensor,
    wire: int,
    nmode: int,
    cutoff: int,
    den_mat: bool = False,
    xrange: int | list = 10,
    prange: int | list = 10,
    npoints: int | list = 100,
    plot: bool = True,
    k: int = 0,
) -> torch.Tensor:
    """Get the discretized Wigner function of the specified mode from a Fock state using the iterative method.

    See https://qutip.org/docs/4.7/modules/qutip/wigner.html

    Args:
        state: The input Fock state tensor or density matrix.
        wire: The Wigner function for the given wire.
        nmode: The mode number of the Fock state.
        cutoff: The Fock space truncation.
        den_mat: Whether to use density matrix representation. Use ``True`` for a Fock density matrix input.
            Default: ``False``
        xrange: The range of quadrature x. Default: 10
        prange: The range of quadrature p. Default: 10
        npoints: The number of discretization points for quadratures. Default: 100
        plot: Whether to plot the Wigner function. Default: ``True``
        k: The index of the Wigner function within the batch to plot. Default: 0
    """
    if den_mat:
        rho = state.reshape(-1, cutoff**nmode, cutoff**nmode)
    else:
        state = state.reshape(-1, cutoff**nmode, 1)
        rho = state @ state.mH
    trace_lst = [i for i in range(nmode) if i != wire]
    reduced_dm = partial_trace(rho, nmode, trace_lst, cutoff)  # (batch, cutoff, cutoff)
    if reduced_dm.ndim == 2:
        reduced_dm = reduced_dm.unsqueeze(0)
    xlist = [-xrange, xrange] if isinstance(xrange, int) else xrange
    plist = [-prange, prange] if isinstance(prange, int) else prange
    if isinstance(npoints, int):
        xlist.append(npoints)
        plist.append(npoints)
    else:
        xlist.append(npoints[0])
        plist.append(npoints[1])
    assert len(xlist) == len(plist) == 3
    xvec = torch.linspace(*xlist, dtype=state.real.dtype, device=state.device)
    pvec = torch.linspace(*plist, dtype=state.real.dtype, device=state.device)
    coef = 2 * dqp.kappa**2 / dqp.hbar
    xlist, plist = torch.meshgrid(xvec, pvec, indexing='ij')
    # alpha = (sqrt(2) * kappa / sqrt(hbar)) * (q + i p) / sqrt(2)
    alpha = coef**0.5 * (xlist + 1.0j * plist) / 2**0.5
    w_list = xlist.new_zeros(cutoff, xlist.shape[-2], xlist.shape[-1]) * 1j
    w_00 = coef * torch.exp(-2 * abs(alpha) ** 2) / torch.pi
    w_list[0] = w_00
    w = reduced_dm[:, 0, 0].reshape(-1, 1, 1) * w_list[0]
    # First row: W_{0i}
    for i in range(1, cutoff):
        # For numerical stability, it is recommended to use cutoff < 80
        w_list[i] = 2 * alpha * w_list[i - 1] / rho.new_tensor(i).sqrt()
        w += 2 * (reduced_dm[:, 0, i].reshape(-1, 1, 1) * w_list[i]).real
    # Remaining rows: W_{ij}, i ≥ 1
    for i in range(1, cutoff):
        # Diagonal element W_{ii}
        sqrt_i = i**0.5
        temp = w_list[i].clone()
        w_list[i] = (2 * alpha.conj() * temp - sqrt_i * w_list[i - 1]) / sqrt_i
        w += reduced_dm[:, i, i].reshape(-1, 1, 1) * w_list[i]
        # Off-diagonal elements W_{ij}, j > i
        for j in range(i + 1, cutoff):
            sqrt_j = j**0.5
            temp2 = (2 * alpha * w_list[j - 1] - sqrt_i * temp) / sqrt_j
            temp = w_list[j].clone()
            w_list[j] = temp2
            w += 2 * (reduced_dm[:, i, j].reshape(-1, 1, 1) * w_list[j]).real
    if plot:
        plot_wigner(w.real, xvec, pvec, k)
    return w.real


def cv_to_wigner(
    state: list,
    wire: int,
    xrange: int | list = 10,
    prange: int | list = 10,
    npoints: int | list = 100,
    plot: bool = True,
    k: int = 0,
    normalize: bool = True,
) -> torch.Tensor:
    """Get the discretized Wigner function of the specified mode from a CV state.

    Args:
        state: The input ``Gaussianstate`` or ``BosonicState``.
        wire: The Wigner function for the given wire.
        xrange: The range of quadrature x. Default: 10
        prange: The range of quadrature p. Default: 10
        npoints: The number of discretization points for quadratures. Default: 100
        plot: Whether to plot the Wigner function. Default: ``True``
        k: The index of the Wigner function within the batch to plot. Default: 0
        normalize: Whether to normalize the Wigner function. Default: ``True``
    """
    cov, mean = state[:2]
    xlist = [-xrange, xrange] if isinstance(xrange, int) else xrange
    plist = [-prange, prange] if isinstance(prange, int) else prange
    if isinstance(npoints, int):
        xlist.append(npoints)
        plist.append(npoints)
    else:
        xlist.append(npoints[0])
        plist.append(npoints[1])
    assert len(xlist) == len(plist) == 3
    xvec = torch.linspace(*xlist, dtype=cov.dtype, device=cov.device)
    pvec = torch.linspace(*plist, dtype=cov.dtype, device=cov.device)
    grid_x, grid_y = torch.meshgrid(xvec, pvec, indexing='ij')
    coords = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)]).mT
    coords2 = coords.unsqueeze(1).unsqueeze(2)  # (npoints, 1, 1, 2)
    coords3 = coords.unsqueeze(-1).unsqueeze(-3)
    if not isinstance(wire, torch.Tensor):
        wire = torch.tensor(wire).reshape(1)
    if cov.ndim == 2:
        cov = cov.unsqueeze(0)
    if mean.ndim == 2:
        mean = mean.unsqueeze(0)
    if cov.ndim == 3:
        cov = cov.unsqueeze(1)
    if mean.ndim == 3:
        mean = mean.unsqueeze(1)
    if len(state) == 2:
        weight = cov.new_ones(1)
    elif len(state) == 3:
        weight = state[-1]
    cov, mean, weight = align_shape(cov, mean, weight)
    nmode = cov.shape[-1] // 2
    idx = torch.cat([wire, wire + nmode])  # xxpp order
    cov = cov[..., idx[:, None], idx]
    mean = mean[..., idx, :] + 0j  # for Gaussian state
    gauss_b = MultivariateNormal(mean.squeeze(-1).real, cov)  # mean shape: (batch, ncomb, 2)
    prob_g = gauss_b.log_prob(coords2).exp()  # (npoints, batch, ncomb)
    exp_real = torch.exp(mean.imag.mT @ torch.linalg.solve(cov, mean.imag) / 2).squeeze(-2, -1)  # (batch, ncomb)
    # (batch, npoints, ncomb)
    exp_imag = torch.exp(
        (coords3 - mean.real.unsqueeze(1)).mT @ torch.linalg.solve(cov, mean.imag).unsqueeze(1) * 1j
    ).squeeze(-2, -1)
    wigner_vals = exp_real.unsqueeze(-2) * prob_g.permute(1, 0, 2) * exp_imag * weight.unsqueeze(-2)
    wigner_vals = wigner_vals.sum(dim=2).reshape(-1, len(xvec), len(pvec)).real
    if normalize:
        # normalize the wigner function
        dx = xvec[1] - xvec[0]
        dp = pvec[1] - pvec[0]
        total_integral = torch.sum(wigner_vals, dim=[1, 2]) * dx * dp
        wigner_vals = wigner_vals / total_integral.reshape(-1, 1, 1)
    if plot:
        plot_wigner(wigner_vals, xvec, pvec, k)
    return wigner_vals
