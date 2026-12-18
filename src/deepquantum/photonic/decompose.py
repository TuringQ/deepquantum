"""Decompose unitary matrices into Clements or Reck interferometers."""

import cmath
import math
import warnings
from collections import defaultdict
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

_VALID_METHODS = (
    'rssr',
    'rsdr',
    'rdsr',
    'rddr',
    'rssl',
    'rsdl',
    'rdsl',
    'rddl',
    'cssr',
    'csdr',
    'cdsr',
    'cddr',
    'cssl',
    'csdl',
    'cdsl',
    'cddl',
)


class UnitaryDecomposer:
    r"""Decompose a unitary into Mach-Zehnder interferometers (MZIs) and a diagonal phase layer.

    Call :meth:`decomp` to obtain the angles in radians. For the returned MZIs
    :math:`M_1,\ldots,M_K` and diagonal layer :math:`D`, the two orderings satisfy

    .. math::

        U_\mathrm{r} &= D T_\mathrm{r}(M_K) \cdots T_\mathrm{r}(M_1), \\
        U_\mathrm{l} &= T_\mathrm{l}(M_1) \cdots T_\mathrm{l}(M_K) D,
        \qquad T_\mathrm{l}(M) = T_\mathrm{r}(M)^{\mathsf T}.

    Torch inputs support forward and reverse differentiation. If either entry in an elimination
    pair vanishes, the angles can still reconstruct the unitary, but their derivatives can depend
    on direction and reverse gradients may be wrong. Differentiable inputs trigger a warning for
    zero or near-zero entries in such pairs, except under ``vmap``.

    Args:
        unitary: NumPy array or Torch tensor of shape ``(N, N)``, or a tensor of shape ``(batch, N, N)``.
        method: Four letters specifying the mesh (Clements ``c`` or Reck ``r``), outer and inner
            phase shifters (single arm ``s`` or double arm ``d`` each), and ordering (``r`` or ``l``).
            Default: ``'cssr'``
    """

    def __init__(self, unitary: np.ndarray | torch.Tensor, method: str = 'cssr') -> None:
        self._is_torch = isinstance(unitary, torch.Tensor)
        self._batched = False
        if isinstance(unitary, np.ndarray):
            if unitary.ndim != 2 or unitary.shape[0] != unitary.shape[1]:
                raise TypeError('The matrix to be decomposed must be a 2D square matrix.')
            self.unitary: np.ndarray | torch.Tensor = np.array(unitary, dtype=np.complex128, copy=True)
            n_dim = self.unitary.shape[0]
            if n_dim > 0 and np.abs(self.unitary @ self.unitary.conj().T - np.eye(n_dim)).mean() > 1e-6:
                warnings.warn(
                    'Make sure the input matrix is unitary, in case of an abnormal computation result.',
                    UserWarning,
                    stacklevel=2,
                )
        elif isinstance(unitary, torch.Tensor):
            if unitary.ndim not in (2, 3) or unitary.shape[-1] != unitary.shape[-2]:
                raise TypeError('The tensor to be decomposed must have shape (N, N) or (batch, N, N).')
            self._batched = unitary.ndim == 3
            complex_dtype = torch.complex128 if unitary.dtype in (torch.float64, torch.complex128) else torch.complex64
            tensor = unitary.to(dtype=complex_dtype)
            if not self._batched:
                tensor = tensor.unsqueeze(0)
            self.unitary = tensor
            self._check_unitary(tensor)
        else:
            raise TypeError('The matrix to be decomposed must be in the type of numpy array or torch tensor.')
        self.method = method

    def decomp(
        self,
    ) -> tuple[dict[str, Any], dict[tuple[int, int], list[Any]], dict[tuple[int, int], Any] | None]:
        r"""Return the MZI angles and diagonal phases in decomposition order.

        NumPy inputs give scalar angles and a phase array of shape ``(N,)``. Torch outputs stay on
        the input device, using float64 for float64 or complex128 inputs and float32 otherwise.
        Batched inputs add a leading batch axis to each angle and phase array, even for one matrix.

        MZI angles are wrapped to :math:`[0,2\pi)`, except that :math:`\phi` has period :math:`4\pi`
        for ``dd`` and both angles have period :math:`4\pi` for ``ds``. Diagonal phases have period
        :math:`2\pi`. Rounding at a boundary can give equivalent angles in different batches.

        Returns:
            A tuple ``(info, dic_mzi, dic_pos)``. The dictionary ``info`` contains ``N``, ``method``,
            ``MZI_list`` (entries ``[mode_j, mode_i, phi, theta]``) and ``phase_angle``. Clements also
            records ``left``, ``right`` and ``phase_angle_ori``. The dictionary ``dic_mzi`` groups angles by
            mode pair. For ``'cssr'`` and ``'cssl'``, ``dic_pos`` supplies the phase positions for
            :meth:`~deepquantum.photonic.ansatz.Clements.dict2data`. Otherwise it is ``None``.
        """
        method = self.method
        if method not in _VALID_METHODS:
            raise LookupError(f'Unsupported decomposition method {method!r}; expected one of {_VALID_METHODS}.')
        transpose = method[0] == 'r' and method[-1] == 'l'
        # Called directly here so that the singular-gradient warning points at the caller of decomp().
        eliminate = self._decomp_c if method[0] == 'c' else self._decomp_r
        floats_to_tensors = False
        if not self._is_torch:
            assert isinstance(self.unitary, np.ndarray)
            info = eliminate(_NumpyWork(self.unitary, transpose))
        elif not self._needs_tensor_path():
            assert isinstance(self.unitary, torch.Tensor)
            matrix = self.unitary[0].detach().resolve_conj().resolve_neg().numpy()
            info = eliminate(_NumpyWork(matrix, transpose))
            floats_to_tensors = True
        else:
            assert isinstance(self.unitary, torch.Tensor)
            info = eliminate(_TorchWork(self.unitary, transpose))
            if not self._batched:
                info = self._convert_info(info, lambda t: t.squeeze(0), lambda t: t.squeeze(0))
        dic_mzi = self.sort_mzi(info)
        dic_pos = self.ps_pos(dic_mzi, info['phase_angle'])
        if floats_to_tensors:
            return self._floats_to_tensors(info, dic_mzi, dic_pos)
        return info, dic_mzi, dic_pos

    def sort_mzi(self, mzi_info: dict[str, Any]) -> dict[tuple[int, int], list[Any]]:
        """Group ``[phi, theta]`` by mode pair in ``MZI_list`` order.

        Each pair of angles is a list of floats or a tensor with a final axis of length two.
        """
        dic_mzi: dict[tuple[int, int], list[Any]] = defaultdict(list)
        for jj, ii, phi, theta in mzi_info['MZI_list']:
            pair = (phi, theta)
            dic_mzi[(jj, ii)].append(torch.stack(pair, dim=-1) if isinstance(phi, torch.Tensor) else list(pair))
        return dic_mzi

    def ps_pos(
        self, dic_mzi: dict[tuple[int, int], list[Any]], phase_angle: np.ndarray | torch.Tensor
    ) -> dict[tuple[int, int], Any] | None:
        r"""Map ``(mode, column)`` to phase angles along the light path.

        For ``'cssr'`` the order is :math:`\phi_1,\theta_1,\ldots,\phi_K,\theta_K,\alpha`, with
        diagonal phase :math:`\alpha`. For ``'cssl'`` the order is reversed. Other methods return ``None``.
        """
        if self.method not in ('cssr', 'cssl'):
            return None

        def split(item: Any) -> list[Any]:
            return list(item.unbind(-1)) if isinstance(item, torch.Tensor) else [float(angle) for angle in item]

        dic_pos: dict[tuple[int, int], Any] = {}
        for mode in range(phase_angle.shape[-1]):
            angles = [angle for item in dic_mzi.get((mode, mode + 1), []) for angle in split(item)]
            phase = phase_angle[..., mode] if isinstance(phase_angle, torch.Tensor) else float(phase_angle[mode])
            column = angles + [phase] if self.method == 'cssr' else [phase, *reversed(angles)]
            for k, angle in enumerate(column):
                dic_pos[(mode, k)] = angle
        return dic_pos

    def _check_unitary(self, tensor: torch.Tensor) -> None:
        """Warn for each batch containing a non-unitary matrix, checking each matrix independently."""
        n_dim = tensor.shape[-1]
        if n_dim == 0:
            return
        tol = 1e-5 if tensor.dtype == torch.complex64 else 1e-6
        with torch._C._DisableFuncTorch():
            tensor, vmapped = _plain_values(tensor)
            tensor = tensor.reshape(-1, n_dim, n_dim)  # vmap adds leading dimensions
            # Average within each matrix only, so unitary entries cannot dilute a non-unitary one.
            if tensor.device.type == 'cpu':
                # NumPy avoids the dispatch overhead of many small tensor operations on the CPU.
                array = tensor.resolve_conj().resolve_neg().numpy()
                unitary_err = np.abs(array @ array.conj().swapaxes(-2, -1) - np.eye(n_dim)).mean(axis=(-2, -1))
                bad = np.flatnonzero(unitary_err > tol).tolist()
            else:
                eye = torch.eye(n_dim, dtype=tensor.real.dtype, device=tensor.device)
                # Explicit real/imag Gram product avoids PyTorch MPS complex .mH matmul bugs.
                gram_re = tensor.real @ tensor.real.mT + tensor.imag @ tensor.imag.mT
                gram_im = tensor.imag @ tensor.real.mT - tensor.real @ tensor.imag.mT
                unitary_err = torch.hypot(gram_re - eye, gram_im).mean(dim=(-2, -1))
                bad = (unitary_err > tol).nonzero().flatten().tolist()
        if bad:
            where = ''
            # Under vmap the indices would refer to the internal layout, so they are only given for a plain batch.
            if self._batched and not vmapped:
                shown = ', '.join(str(i) for i in bad[:5]) + (', ...' if len(bad) > 5 else '')
                where = f' (batch indices {shown})'
            warnings.warn(
                f'Make sure the input matrix is unitary{where}, in case of an abnormal computation result.',
                UserWarning,
                stacklevel=3,
            )

    def _needs_tensor_path(self) -> bool:
        """Use NumPy only for a single plain CPU matrix that needs no derivatives."""
        tensor = self.unitary
        assert isinstance(tensor, torch.Tensor)
        if tensor.shape[0] != 1 or tensor.device.type != 'cpu' or type(tensor) is not torch.Tensor:
            return True
        if torch._C._functorch.is_functorch_wrapped_tensor(tensor):
            return True
        return _derivative_levels(tensor)[0]

    def _decomp_r(self, work: '_NumpyWork | _TorchWork') -> dict[str, Any]:
        """Eliminate pairs of columns in the triangular Reck mesh."""
        method = self.method
        n_dim = work.n
        info: dict[str, Any] = {'N': n_dim, 'method': method, 'MZI_list': []}
        work.split('cols')
        for i in range(n_dim):
            ii = n_dim - 1 - i
            for jj in range(ii)[::-1]:
                a = work.entry(ii, ii)
                b = work.entry(ii, jj)
                phi, theta = work.angles(a, b, negate_ratio=True, negate_phase=True)
                work.rotate('cols', jj, ii, phi, theta, method, inverse=True, transpose=False)
                info['MZI_list'].append([jj, ii, phi, theta])
        work.join()
        _wrap_mzi_angles(info['MZI_list'], method)
        info['phase_angle'] = _period_cut(work.phase_array(work.diagonal_phases()), 2 * np.pi)
        _warn_singular_gradient(work.singular)
        return info

    def _decomp_c(self, work: '_NumpyWork | _TorchWork') -> dict[str, Any]:
        """Alternate row and column eliminations along anti-diagonals of the Clements mesh.

        Move the MZIs on the opposite side through the diagonal layer to match the requested ordering.
        """
        method = self.method
        left_mode = method[-1] == 'l'
        n_dim = work.n
        info: dict[str, Any] = {'N': n_dim, 'method': method, 'MZI_list': [], 'right': [], 'left': []}
        for i in range(n_dim - 1):
            if i % 2:
                work.split('rows')
                for j in range(i + 1):
                    jj = j
                    ii = n_dim - 1 - i + j
                    a = work.entry(ii - 1, jj)
                    b = work.entry(ii, jj)
                    phi, theta = work.angles(a, b, negate_ratio=False, negate_phase=not left_mode)
                    # T_r @ U for right-ordered methods, T_l^{-1} @ U for left-ordered ones
                    work.rotate('rows', ii - 1, ii, phi, theta, method, inverse=left_mode, transpose=left_mode)
                    info['left'].append([ii - 1, ii, phi, theta])
            else:
                work.split('cols')
                for j in range(i + 1)[::-1]:
                    jj = j
                    ii = n_dim - 1 - i + j
                    a = work.entry(ii, jj + 1)
                    b = work.entry(ii, jj)
                    phi, theta = work.angles(a, b, negate_ratio=True, negate_phase=not left_mode)
                    # U @ T_r^{-1} for right-ordered methods, U @ T_l for left-ordered ones
                    work.rotate('cols', jj, jj + 1, phi, theta, method, inverse=not left_mode, transpose=left_mode)
                    info['right'].append([jj, jj + 1, phi, theta])
            work.join()
        _warn_singular_gradient(work.singular)
        phase_list = work.diagonal_phases()
        info['phase_angle_ori'] = work.phase_array(phase_list)
        kept, moved = (info['left'], info['right']) if left_mode else (info['right'], info['left'])
        # Kept entries are shared with 'right' or 'left' and wrapped there too; moved ones keep their raw angles.
        info['MZI_list'].extend(kept)
        for jj, ii, phi, theta in reversed(moved):
            phi_, theta_, phase_list[jj], phase_list[ii] = _clements_diagonal_transform(
                phi, theta, phase_list[jj], phase_list[ii], method
            )
            info['MZI_list'].append([jj, ii, phi_, theta_])
        _wrap_mzi_angles(info['MZI_list'], method)
        info['phase_angle'] = _period_cut(work.phase_array(phase_list), 2 * np.pi)
        return info

    def _floats_to_tensors(
        self,
        info: dict[str, Any],
        dic_mzi: dict[tuple[int, int], list[Any]],
        dic_pos: dict[tuple[int, int], Any] | None,
    ) -> tuple[dict[str, Any], dict[tuple[int, int], list[Any]], dict[tuple[int, int], Any] | None]:
        """Restore the input device, real dtype and batch axis after NumPy elimination.

        Pack angles in one tensor and return views. Wrap again after rounding to the output dtype.
        """
        assert isinstance(self.unitary, torch.Tensor)
        dtype, device = self.unitary.real.dtype, self.unitary.device
        lead = (1,) if self._batched else ()
        period_theta, period_phi = _get_periods(info['method'])
        lists = [key for key in ('MZI_list', 'right', 'left') if key in info]
        # Clements entries kept on their side of the phase layer appear in two lists; convert each object once.
        entries = {id(entry): entry for key in lists for entry in info[key]}
        # Only MZI_list is wrapped; the moved entries of 'right' or 'left' keep their raw angles.
        wrapped = {id(entry) for entry in info['MZI_list']}
        angles = [angle for entry in entries.values() for angle in entry[2:]]
        pairs = [angle for items in dic_mzi.values() for item in items for angle in item]
        positions = [] if dic_pos is None else list(dic_pos.values())
        np_dtype = np.float64 if dtype == torch.float64 else np.float32  # complex128 or complex64 input
        values = np.array(angles + pairs + positions, dtype=np_dtype)
        if np_dtype != np.float64:
            # A wrapped float64 angle just below its period can round up to the period in float32.
            periods = [
                period
                for key in entries
                for period in ((period_phi, period_theta) if key in wrapped else (math.inf, math.inf))
            ]
            periods += [period_phi, period_theta] * (len(pairs) // 2) + [2 * np.pi] * len(positions)
            values = _fold_period(values, np.array(periods, dtype=np_dtype))
        flat = torch.from_numpy(values).to(device=device)
        n_angle, n_pair = len(angles), len(pairs)
        angle_views = iter(flat[:n_angle].view(-1, *lead).unbind(0))
        pair_views = iter(flat[n_angle : n_angle + n_pair].view(-1, *lead, 2).unbind(0))
        position_views = flat[n_angle + n_pair :].view(-1, *lead).unbind(0)

        views = {key: (next(angle_views), next(angle_views)) for key in entries}
        converted: dict[str, Any] = {'N': info['N'], 'method': info['method']}
        for key in lists:
            converted[key] = [[entry[0], entry[1], *views[id(entry)]] for entry in info[key]]
        for key in ('phase_angle', 'phase_angle_ori'):
            if key in info:
                phases = info[key].astype(np_dtype)
                if key == 'phase_angle' and np_dtype != np.float64:
                    phases = _fold_period(phases, np_dtype(2 * np.pi))
                converted[key] = torch.from_numpy(phases).to(device=device).reshape(*lead, -1)
        tensor_mzi: dict[tuple[int, int], list[Any]] = defaultdict(list)
        for key, items in dic_mzi.items():
            tensor_mzi[key] = [next(pair_views) for _ in items]
        tensor_pos = None if dic_pos is None else dict(zip(dic_pos, position_views, strict=True))
        return converted, tensor_mzi, tensor_pos

    @staticmethod
    def _convert_info(
        info: dict[str, Any], angle_fn: Callable[[Any], Any], array_fn: Callable[[Any], Any]
    ) -> dict[str, Any]:
        """Apply ``angle_fn`` to every MZI angle and ``array_fn`` to every phase array of ``info``."""
        converted: dict[str, Any] = {'N': info['N'], 'method': info['method']}
        for key in ('MZI_list', 'right', 'left'):
            if key in info:
                converted[key] = [[jj, ii, angle_fn(phi), angle_fn(theta)] for jj, ii, phi, theta in info[key]]
        for key in ('phase_angle', 'phase_angle_ori'):
            if key in info:
                converted[key] = array_fn(info[key])
        return converted


def _get_periods(method: str) -> tuple[float, float]:
    """Return ``(period_theta, period_phi)`` for a decomposition method."""
    if 'dd' in method:
        return 2 * np.pi, 4 * np.pi
    if 'ds' in method:
        return 4 * np.pi, 4 * np.pi
    return 2 * np.pi, 2 * np.pi


def _fold_period(angle: Any, period: Any) -> Any:
    """Fold angles rounded up to the period back to zero without losing the gradient."""
    if isinstance(angle, torch.Tensor):
        return torch.where(angle >= period, angle - period, angle)
    if isinstance(angle, np.ndarray):
        return np.where(angle >= period, angle - period, angle)
    return angle - period if angle >= period else angle


def _period_cut(input_angle: Any, period: float = 2 * np.pi) -> Any:
    """Wrap an angle into :math:`[0,p)` for period :math:`p`."""
    if isinstance(input_angle, torch.Tensor):
        return _fold_period(torch.remainder(input_angle, period), period)
    if isinstance(input_angle, np.ndarray):
        return _fold_period(input_angle - np.floor(input_angle / period) * period, period)
    return _fold_period(float(input_angle - math.floor(input_angle / period) * period), period)


def _wrap_mzi_angles(entries: list[list[Any]], method: str) -> None:
    """Wrap the two columns of MZI angles in place using their respective periods."""
    if not entries:
        return
    period_theta, period_phi = _get_periods(method)
    if isinstance(entries[0][2], torch.Tensor):
        phis = _period_cut(torch.stack([entry[2] for entry in entries]), period_phi).unbind(0)
        thetas = _period_cut(torch.stack([entry[3] for entry in entries]), period_theta).unbind(0)
    else:
        phis = _period_cut(np.array([entry[2] for entry in entries]), period_phi).tolist()
        thetas = _period_cut(np.array([entry[3] for entry in entries]), period_theta).tolist()
    for entry, phi, theta in zip(entries, phis, thetas, strict=True):
        entry[2], entry[3] = phi, theta


def _calc_factor_inverse(method: str, phi: Any, theta: Any) -> Any:
    """Compute the global phase factor of :math:`T^{-1}`."""
    exp = torch.exp if isinstance(theta, torch.Tensor) else cmath.exp
    if 'sd' in method:
        return -1j
    if 'ss' in method:
        return -1j * exp(-0.5j * theta)
    if 'dd' in method:
        return -1j * exp(-0.5j * (theta - phi))
    if 'ds' in method:
        return -1j * exp(0.5j * phi)
    raise ValueError(f'Unsupported decomposition method {method!r}.')


def _mzi_block(phi: Any, theta: Any, method: str, *, inverse: bool, transpose: bool) -> tuple[Any, Any, Any, Any]:
    """Return the four entries of the MZI block in row-major order after inversion or transposition as requested."""
    if isinstance(theta, torch.Tensor):
        cos, sin, exp = torch.cos, torch.sin, torch.exp
    else:
        cos, sin, exp = math.cos, math.sin, cmath.exp
    factor = _calc_factor_inverse(method, phi, theta)
    if not inverse:
        factor = factor.conj() if isinstance(factor, torch.Tensor) else factor.conjugate()
    c = cos(theta / 2)
    s = sin(theta / 2)
    if inverse:
        ep = exp(-1j * phi)
        m00, m01 = factor * ep * s, factor * ep * c
        m10, m11 = factor * c, -factor * s
    else:
        ep = exp(1j * phi)
        m00, m01 = factor * ep * s, factor * c
        m10, m11 = factor * ep * c, -factor * s
    if transpose:  # T_l = T_r^T
        m01, m10 = m10, m01
    return m00, m01, m10, m11


def _derivative_levels(tensor: torch.Tensor) -> tuple[bool, bool]:
    """Detect reverse gradients, forward tangents and ``vmap`` levels through nested Torch wrappers."""
    functorch = torch._C._functorch
    differentiable = tensor.requires_grad and torch.is_grad_enabled()
    differentiable = differentiable or torch.autograd.forward_ad.unpack_dual(tensor).tangent is not None
    vmapped = False
    while functorch.is_functorch_wrapped_tensor(tensor):
        differentiable = differentiable or functorch.is_gradtrackingtensor(tensor)
        vmapped = vmapped or functorch.is_batchedtensor(tensor)
        tensor = functorch.get_unwrapped(tensor)
    return differentiable, vmapped


def _plain_values(tensor: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Unwrap a tensor for validation, moving any ``vmap`` axes to the front.

    Keep ``torch.func`` disabled while reading the result so transforms do not wrap it again.
    """
    functorch = torch._C._functorch
    vmapped = False
    while functorch.is_functorch_wrapped_tensor(tensor):
        if functorch.is_batchedtensor(tensor):
            tensor = functorch.get_unwrapped(tensor).movedim(functorch.maybe_get_bdim(tensor), 0)
            vmapped = True
        else:
            tensor = functorch.get_unwrapped(tensor)
    return tensor.detach(), vmapped


def _track_singular_pair(
    singular: torch.Tensor | None, abs_a: torch.Tensor, abs_b: torch.Tensor
) -> torch.Tensor | None:
    """Track batch entries where either component of an elimination pair is close to zero."""
    with torch.no_grad():
        tol = 100 * torch.finfo(abs_a.dtype).eps
        hit = torch.minimum(abs_a, abs_b) <= tol
    return hit if singular is None else singular | hit


def _warn_singular_gradient(singular: torch.Tensor | None) -> None:
    """Warn once per decomposition if a differentiable input hit a singular elimination pair."""
    if singular is not None and bool(singular.any()):
        warnings.warn(
            'The unitary has a zero entry during the decomposition (e.g. identity, permutation or block-diagonal '
            'blocks). The decomposed angles have no gradient there, so gradients through the decomposition may '
            'be wrong.',
            UserWarning,
            stacklevel=4,
        )


def _clements_diagonal_transform(phi: Any, theta: Any, a1: Any, a2: Any, method: str) -> tuple[Any, Any, Any, Any]:
    """Move an MZI through a phase layer using :math:`T^{-1}D = D'T'`."""
    theta_ = theta
    phi_ = a1 - a2
    if 'sd' in method:
        b1 = a2 - phi + np.pi
        b2 = a2 + np.pi
    elif 'ss' in method:
        b1 = a2 - phi + np.pi - theta
        b2 = a2 + np.pi - theta
    elif 'dd' in method:
        b1 = a2 - phi + np.pi - theta + (phi + phi_) / 2
        b2 = a2 + np.pi - theta + (phi + phi_) / 2
    elif 'ds' in method:
        b1 = a2 - phi + np.pi + (phi + phi_) / 2
        b2 = a2 + np.pi + (phi + phi_) / 2
    else:
        raise ValueError(f'Unsupported decomposition method {method!r}.')
    return phi_, theta_, b1, b2


class _NumpyWork:
    """Eliminate a single matrix in place on a private complex128 copy."""

    def __init__(self, unitary: np.ndarray, transpose: bool) -> None:
        self.work = np.array(unitary.T if transpose else unitary, dtype=np.complex128, copy=True)
        self.n = self.work.shape[-1]
        self.singular = None

    def split(self, axis: str) -> None:
        """Keep rows and columns in the same array."""

    def join(self) -> None:
        """Keep the updated array in place."""

    def entry(self, row: int, col: int) -> complex:
        return complex(self.work[row, col])

    def angles(self, a: complex, b: complex, *, negate_ratio: bool, negate_phase: bool) -> tuple[float, float]:
        r"""Compute the relative phase and :math:`\theta=2\operatorname{atan2}(|a|,|b|)`."""
        q = a if b == 0 else a * b.conjugate()  # phase of a / b without dividing
        phase = cmath.phase(-q if negate_ratio else q)
        return (-phase if negate_phase else phase), 2 * math.atan2(abs(a), abs(b))

    def rotate(
        self, axis: str, i0: int, i1: int, phi: float, theta: float, method: str, *, inverse: bool, transpose: bool
    ) -> None:
        """Apply the MZI to two rows or columns in place."""
        m00, m01, m10, m11 = _mzi_block(phi, theta, method, inverse=inverse, transpose=transpose)
        if axis == 'rows':
            row0, row1 = self.work[i0].copy(), self.work[i1].copy()
            self.work[i0] = m00 * row0 + m01 * row1
            self.work[i1] = m10 * row0 + m11 * row1
        else:
            col0, col1 = self.work[:, i0].copy(), self.work[:, i1].copy()
            self.work[:, i0] = col0 * m00 + col1 * m10
            self.work[:, i1] = col0 * m01 + col1 * m11

    def diagonal_phases(self) -> list[float]:
        return [float(phase) for phase in np.angle(np.diag(self.work))]

    @staticmethod
    def phase_array(phases: list[Any]) -> np.ndarray:
        return np.array(phases, dtype=np.float64)


def _magnitude_and_sign(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return magnitude and unit phase without squaring tiny MPS components."""
    if z.device.type != 'mps':
        return z.abs(), torch.sgn(z)
    # On MPS both abs and sgn can lose a nonzero complex input when x**2 + y**2
    # underflows. Divide the real components separately: complex division also squares the divisor.
    scale = torch.maximum(z.real.abs(), z.imag.abs()).detach()
    scale = torch.where(scale == 0, 1.0, scale)
    scaled = torch.complex(z.real / scale, z.imag / scale)
    return scaled.abs() * scale, torch.sgn(scaled)


class _TorchWork:
    """Split each batch into rows or columns once per sweep and replace two at each step."""

    def __init__(self, unitary: torch.Tensor, transpose: bool) -> None:
        self.matrix = unitary.mT if transpose else unitary
        self.n = self.matrix.shape[-1]
        self.parts: list[torch.Tensor] = []
        self.axis = ''
        # Track singular pairs whenever derivatives may flow, except under vmap where the check cannot sync.
        differentiable, vmapped = _derivative_levels(unitary)
        self.track = differentiable and not vmapped
        self.singular: torch.Tensor | None = None

    def split(self, axis: str) -> None:
        self.axis = axis
        self.parts = list(self.matrix.unbind(-2 if axis == 'rows' else -1))

    def join(self) -> None:
        self.matrix = torch.stack(self.parts, dim=-2 if self.axis == 'rows' else -1)
        self.parts = []

    def entry(self, row: int, col: int) -> torch.Tensor:
        return self.parts[row][:, col] if self.axis == 'rows' else self.parts[col][:, row]

    def angles(
        self, a: torch.Tensor, b: torch.Tensor, *, negate_ratio: bool, negate_phase: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Compute the MZI angles from unit phases and scaled magnitudes.

        Evaluating :math:`\arg(a\bar b)` directly can underflow in the backward pass for tiny inputs.
        """
        abs_a, sgn_a = _magnitude_and_sign(a)
        abs_b, sgn_b = _magnitude_and_sign(b)
        if self.track:
            self.singular = _track_singular_pair(self.singular, abs_a, abs_b)
        q = torch.where(b == 0, sgn_a, sgn_a * sgn_b.conj())  # phase of a / b without dividing
        phase = torch.angle(-q if negate_ratio else q)
        # atan2 is invariant under common positive scaling. Normalize the pair so its
        # squared norm cannot underflow in backward, keeping atan2(0, 0) unchanged.
        scale = torch.maximum(abs_a, abs_b).detach()
        scale = torch.where(scale == 0, 1.0, scale)
        theta = 2 * torch.atan2(abs_a / scale, abs_b / scale)
        return (-phase if negate_phase else phase), theta

    def rotate(
        self,
        axis: str,
        i0: int,
        i1: int,
        phi: torch.Tensor,
        theta: torch.Tensor,
        method: str,
        *,
        inverse: bool,
        transpose: bool,
    ) -> None:
        """Replace two rows or columns with their MZI outputs."""
        block = _mzi_block(phi, theta, method, inverse=inverse, transpose=transpose)
        m00, m01, m10, m11 = (m.unsqueeze(-1) for m in block)
        p0, p1 = self.parts[i0], self.parts[i1]
        if axis == 'rows':
            self.parts[i0], self.parts[i1] = m00 * p0 + m01 * p1, m10 * p0 + m11 * p1
        else:
            self.parts[i0], self.parts[i1] = p0 * m00 + p1 * m10, p0 * m01 + p1 * m11

    def diagonal_phases(self) -> list[torch.Tensor]:
        return list(torch.angle(torch.diagonal(self.matrix, dim1=-2, dim2=-1)).unbind(-1))

    @staticmethod
    def phase_array(phases: list[Any]) -> torch.Tensor:
        return torch.stack(phases, dim=-1)
