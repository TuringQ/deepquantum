"""Photonic quantum gates"""

import copy
import itertools
from typing import Any

import torch
from torch import nn

import deepquantum.photonic as dqp

from ..qmath import is_unitary
from ..utils import _as_real_tensor, _default_complex_dtype, apply_complex_fix
from .bargmann import BargmannPolyExp, _gaussian_bargmann, passive_bargmann
from .gradient import _coupling_fields
from .operation import Delay, Gate
from .qmath import _times_i, ladder_ops


class SingleGate(Gate):
    """A base class for single-mode photonic quantum gates.

    Args:
        name: The name of the gate. Default: ``None``
        inputs: The parameters of the gate. Default: ``None``
        nmode: The number of modes that the quantum operation acts on. Default: 1
        wires: The indices of the modes that the quantum operation acts on. Default: ``None``
        cutoff: The Fock space truncation. Default: ``None``
        den_mat: Whether to use density matrix representation. Default: ``False``
        requires_grad: Whether the parameter is ``nn.Parameter`` or ``buffer``.
            Default: ``False`` (which means ``buffer``)
    """

    def __init__(
        self,
        name: str | None = None,
        inputs: Any = None,
        nmode: int = 1,
        wires: int | list[int] | None = None,
        cutoff: int | None = None,
        den_mat: bool = False,
        requires_grad: bool = False,
    ) -> None:
        super().__init__(name=name, nmode=nmode, wires=wires, cutoff=cutoff, den_mat=den_mat)
        assert len(self.wires) == 1, f'{self.name} must act on one mode'
        self.requires_grad = requires_grad
        self.init_para(inputs)


class DoubleGate(Gate):
    """A base class for two-mode photonic quantum gates.

    Args:
        name: The name of the gate. Default: ``None``
        inputs: The parameters of the gate. Default: ``None``
        nmode: The number of modes that the quantum operation acts on. Default: 2
        wires: The indices of the modes that the quantum operation acts on. Default: ``None``
        cutoff: The Fock space truncation. Default: ``None``
        den_mat: Whether to use density matrix representation. Default: ``False``
        requires_grad: Whether the parameter is ``nn.Parameter`` or ``buffer``.
            Default: ``False`` (which means ``buffer``)
    """

    def __init__(
        self,
        name: str | None = None,
        inputs: Any = None,
        nmode: int = 2,
        wires: int | list[int] | None = None,
        cutoff: int | None = None,
        den_mat: bool = False,
        requires_grad: bool = False,
    ) -> None:
        if wires is None:
            wires = [0, 1]
        super().__init__(name=name, nmode=nmode, wires=wires, cutoff=cutoff, den_mat=den_mat)
        assert len(self.wires) == 2, f'{self.name} must act on two modes'
        self.requires_grad = requires_grad
        self.init_para(inputs)


class PhaseShift(SingleGate):
    r"""Phase Shifter.

    **Matrix Representation:**

    .. math::

        U_{\text{PS}}(\theta) = e^{i\theta}

    **Symplectic Transformation:**

    .. math::

        PS^\dagger(\theta)
        \begin{pmatrix}
            \hat{x} \\
            \hat{p} \\
        \end{pmatrix}
        PS(\theta) =
        \begin{pmatrix}
            \cos\theta & -\sin\theta \\
            \sin\theta &  \cos\theta \\
        \end{pmatrix}
        \begin{pmatrix}
            \hat{x} \\
            \hat{p} \\
        \end{pmatrix}

    Args:
        inputs: The parameter of the gate. Default: ``None``
        nmode: The number of modes that the quantum operation acts on. Default: 1
        wires: The indices of the modes that the quantum operation acts on. Default: ``None``
        cutoff: The Fock space truncation. Default: ``None``
        den_mat: Whether to use density matrix representation. Default: ``False``
        requires_grad: Whether the parameter is ``nn.Parameter`` or ``buffer``.
            Default: ``False`` (which means ``buffer``)
        inv_mode: Whether the rotation in the phase space is clockwise. Default: ``False``
    """

    def __init__(
        self,
        inputs: Any = None,
        nmode: int = 1,
        wires: int | list[int] | None = None,
        cutoff: int | None = None,
        den_mat: bool = False,
        requires_grad: bool = False,
        inv_mode: bool = False,
    ) -> None:
        self.inv_mode = inv_mode
        super().__init__(
            name='PhaseShift',
            inputs=inputs,
            nmode=nmode,
            wires=wires,
            cutoff=cutoff,
            den_mat=den_mat,
            requires_grad=requires_grad,
        )
        self.npara = 1

    def inputs_to_tensor(self, inputs: Any = None) -> torch.Tensor:
        """Convert inputs to torch.Tensor."""
        while isinstance(inputs, list):
            inputs = inputs[0]
        if inputs is None:
            inputs = torch.rand(1)[0] * 2 * torch.pi
        return _as_real_tensor(inputs)

    def get_matrix(self, theta: Any) -> torch.Tensor:
        """Get the local unitary matrix acting on creation operators."""
        # correspond to: U a^+ U^+ = u^T @ a^+
        theta = self.inputs_to_tensor(theta)
        if self.inv_mode:
            theta = -theta
        return torch.exp(_times_i(theta)).reshape(1, 1)

    def update_matrix(self) -> torch.Tensor:
        """Update the local unitary matrix acting on creation operators."""
        matrix = self.get_matrix(self.theta)
        self.matrix = matrix.detach()
        return matrix

    def get_matrix_state(self, matrix: torch.Tensor) -> torch.Tensor:
        """Get the local transformation matrix acting on Fock state tensors."""
        return torch.stack([matrix[0, 0] ** n for n in range(self.cutoff)]).reshape(-1).diag_embed()

    def get_transform_xp(self, theta: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """Get the local affine symplectic transformation acting on quadrature operators in ``xxpp`` order."""
        theta = self.inputs_to_tensor(theta)
        if self.inv_mode:
            theta = -theta
        cos = torch.cos(theta)
        sin = torch.sin(theta)
        matrix_xp = torch.stack([cos, -sin, sin, cos]).reshape(2, 2)
        vector_xp = torch.zeros(2, 1, dtype=theta.dtype, device=theta.device)
        return matrix_xp, vector_xp

    def update_transform_xp(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Update the local affine symplectic transformation acting on quadrature operators in ``xxpp`` order."""
        matrix_xp, vector_xp = self.get_transform_xp(self.theta)
        self.matrix_xp = matrix_xp.detach()
        self.vector_xp = vector_xp.detach()
        return matrix_xp, vector_xp

    def get_bargmann(self) -> BargmannPolyExp:
        """Get the Bargmann representation of the gate."""
        return passive_bargmann(self.update_matrix())

    def init_para(self, inputs: Any = None) -> None:
        """Initialize the parameters."""
        theta = self.inputs_to_tensor(inputs)
        if self.requires_grad:
            self.theta = nn.Parameter(theta)
        else:
            self.register_buffer('theta', theta)
        self.update_matrix()
        self.update_transform_xp()

    def extra_repr(self) -> str:
        theta = -self.theta if self.inv_mode else self.theta
        return f'wires={self.wires}, theta={theta.item()}'


class BeamSplitter(DoubleGate):
    r"""Beam Splitter.

    See https://arxiv.org/abs/2004.11002 Eq.(42b)

    **Matrix Representation:**

    .. math::

        U_{\text{BS}}(\theta, \phi) =
            \begin{pmatrix}
                \cos\left(\theta\right)           & -e^{-i\phi} \sin\left(\theta\right) \\
                e^{i\phi} \sin\left(\theta\right) & \cos\left(\theta\right)             \\
            \end{pmatrix}

    **Symplectic Transformation:**

    .. math::

        BS^\dagger(\theta, \phi)
        \begin{pmatrix}
            \hat{x}_1 \\
            \hat{x}_2 \\
            \hat{p}_1 \\
            \hat{p}_2 \\
        \end{pmatrix}
        BS(\theta, \phi) =
        \begin{pmatrix}
            \mathrm{Re}(U_{\text{BS}}) & -\mathrm{Im}(U_{\text{BS}}) \\
            \mathrm{Im}(U_{\text{BS}}) &  \mathrm{Re}(U_{\text{BS}}) \\
        \end{pmatrix}
        \begin{pmatrix}
            \hat{x}_1 \\
            \hat{x}_2 \\
            \hat{p}_1 \\
            \hat{p}_2 \\
        \end{pmatrix}

    Args:
        inputs: The parameters of the gate (:math:`\theta` and :math:`\phi`). Default: ``None``
        nmode: The number of modes that the quantum operation acts on. Default: 2
        wires: The indices of the modes that the quantum operation acts on. Default: ``None``
        cutoff: The Fock space truncation. Default: ``None``
        den_mat: Whether to use density matrix representation. Default: ``False``
        requires_grad: Whether the parameters are ``nn.Parameter`` or ``buffer``.
            Default: ``False`` (which means ``buffer``)
    """

    def __init__(
        self,
        inputs: Any = None,
        nmode: int = 2,
        wires: list[int] | None = None,
        cutoff: int | None = None,
        den_mat: bool = False,
        requires_grad: bool = False,
    ) -> None:
        super().__init__(
            name='BeamSplitter',
            inputs=inputs,
            nmode=nmode,
            wires=wires,
            cutoff=cutoff,
            den_mat=den_mat,
            requires_grad=requires_grad,
        )
        self.npara = 2

    def inputs_to_tensor(self, inputs: Any = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert inputs to torch.Tensor."""
        if inputs is None:
            theta = torch.rand(1)[0] * 2 * torch.pi
            phi = torch.rand(1)[0] * 2 * torch.pi
        else:
            theta = inputs[0]
            phi = inputs[1]
        return _as_real_tensor(theta), _as_real_tensor(phi)

    def get_matrix(self, theta: Any, phi: Any) -> torch.Tensor:
        """Get the local unitary matrix acting on creation operators."""
        # correspond to: U a^+ U^+ = u^T @ a^+
        theta, phi = self.inputs_to_tensor([theta, phi])
        cos = torch.cos(theta) + 0j
        sin = torch.sin(theta) + 0j
        i_phi = _times_i(phi)
        return torch.stack([cos, -torch.exp(-i_phi) * sin, torch.exp(i_phi) * sin, cos]).reshape(2, 2)

    def update_matrix(self) -> torch.Tensor:
        """Update the local unitary matrix acting on creation operators."""
        matrix = self.get_matrix(self.theta, self.phi)
        self.matrix = matrix.detach()
        return matrix

    def get_matrix_state(self, matrix: torch.Tensor) -> torch.Tensor:
        """Get the local transformation matrix acting on Fock state tensors.

        See https://arxiv.org/pdf/2004.11002.pdf Eq.(74) and Eq.(75)
        """
        sqrt = torch.sqrt(torch.arange(self.cutoff, dtype=matrix.real.dtype, device=matrix.device))
        tran_mat = matrix.new_zeros([self.cutoff] * 4)
        tran_mat[0, 0, 0, 0] = 1.0
        # rank 3
        for m in range(self.cutoff):
            for n in range(self.cutoff - m):
                p = m + n
                if 0 < p < self.cutoff:
                    tran_mat[m, n, p, 0] = (
                        sqrt[m] / sqrt[p] * matrix[0, 0] * tran_mat[m - 1, n, p - 1, 0].clone()
                        + sqrt[n] / sqrt[p] * matrix[1, 0] * tran_mat[m, n - 1, p - 1, 0].clone()
                    )
        # rank 4
        for m in range(self.cutoff):
            for n in range(self.cutoff):
                for p in range(self.cutoff):
                    q = m + n - p
                    if 0 < q < self.cutoff:
                        tran_mat[m, n, p, q] = (
                            sqrt[m] / sqrt[q] * matrix[0, 1] * tran_mat[m - 1, n, p, q - 1].clone()
                            + sqrt[n] / sqrt[q] * matrix[1, 1] * tran_mat[m, n - 1, p, q - 1].clone()
                        )
        return tran_mat

    def get_transform_xp(self, theta: Any, phi: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """Get the local affine symplectic transformation acting on quadrature operators in ``xxpp`` order."""
        theta, phi = self.inputs_to_tensor([theta, phi])
        matrix = self.get_matrix(theta, phi)
        # correspond to: U a^+ U^+ = u^T @ a^+ and U^+ a U = u @ a
        # correspond to: U a U^+ = (u^*)^T @ a and U^+ a^+ U = u^* @ a^+
        matrix_xp = torch.cat(
            [torch.cat([matrix.real, -matrix.imag], dim=-1), torch.cat([matrix.imag, matrix.real], dim=-1)], dim=-2
        ).reshape(4, 4)
        vector_xp = torch.zeros(4, 1, dtype=theta.dtype, device=theta.device)
        return matrix_xp, vector_xp

    def update_transform_xp(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Update the local affine symplectic transformation acting on quadrature operators in ``xxpp`` order."""
        matrix_xp, vector_xp = self.get_transform_xp(self.theta, self.phi)
        self.matrix_xp = matrix_xp.detach()
        self.vector_xp = vector_xp.detach()
        return matrix_xp, vector_xp

    def get_bargmann(self) -> BargmannPolyExp:
        """Get the Bargmann representation of the gate."""
        return passive_bargmann(self.update_matrix())

    def init_para(self, inputs: Any = None) -> None:
        """Initialize the parameters."""
        theta, phi = self.inputs_to_tensor(inputs)
        if self.requires_grad:
            self.theta = nn.Parameter(theta)
            self.phi = nn.Parameter(phi)
        else:
            self.register_buffer('theta', theta)
            self.register_buffer('phi', phi)
        self.update_matrix()
        self.update_transform_xp()

    def extra_repr(self) -> str:
        return f'wires={self.wires}, theta={self.theta.item()}, phi={self.phi.item()}'


class MZI(BeamSplitter):
    r"""Mach-Zehnder Interferometer.

    **Matrix Representation:**

    .. math::

        \newcommand{\th}{\frac{\theta}{2}}

        U_{\text{MZI}}(\theta, \phi) = ie^{i\theta/2}
            \begin{pmatrix}
                e^{i\phi} \sin\left(\th\right) &  \cos\left(\th\right) \\
                e^{i\phi} \cos\left(\th\right) & -\sin\left(\th\right) \\
            \end{pmatrix}

    or when ``phi_first`` is ``False``:

    .. math::

        \newcommand{\th}{\frac{\theta}{2}}

        U_{\text{MZI}}(\theta, \phi) = ie^{i\theta/2}
            \begin{pmatrix}
                e^{i\phi} \sin\left(\th\right) & e^{i\phi} \cos\left(\th\right) \\
                \cos\left(\th\right)           & -\sin\left(\th\right)          \\
            \end{pmatrix}

    **Symplectic Transformation:**

    .. math::

        MZI^\dagger(\theta, \phi)
        \begin{pmatrix}
            \hat{x}_1 \\
            \hat{x}_2 \\
            \hat{p}_1 \\
            \hat{p}_2 \\
        \end{pmatrix}
        MZI(\theta, \phi) =
        \begin{pmatrix}
            \mathrm{Re}(U_{\text{MZI}}) & -\mathrm{Im}(U_{\text{MZI}}) \\
            \mathrm{Im}(U_{\text{MZI}}) &  \mathrm{Re}(U_{\text{MZI}}) \\
        \end{pmatrix}
        \begin{pmatrix}
            \hat{x}_1 \\
            \hat{x}_2 \\
            \hat{p}_1 \\
            \hat{p}_2 \\
        \end{pmatrix}

    Args:
        inputs: The parameters of the gate (:math:`\theta` and :math:`\phi`). Default: ``None``
        nmode: The number of modes that the quantum operation acts on. Default: 2
        wires: The indices of the modes that the quantum operation acts on. Default: ``None``
        cutoff: The Fock space truncation. Default: ``None``
        den_mat: Whether to use density matrix representation. Default: ``False``
        phi_first: Whether :math:`\phi` is the first phase shifter. Default: ``True``
        requires_grad: Whether the parameters are ``nn.Parameter`` or ``buffer``.
            Default: ``False`` (which means ``buffer``)
    """

    def __init__(
        self,
        inputs: Any = None,
        nmode: int = 2,
        wires: list[int] | None = None,
        cutoff: int | None = None,
        den_mat: bool = False,
        phi_first: bool = True,
        requires_grad: bool = False,
    ) -> None:
        self.phi_first = phi_first
        super().__init__(
            inputs=inputs, nmode=nmode, wires=wires, cutoff=cutoff, den_mat=den_mat, requires_grad=requires_grad
        )
        self.name = 'MZI'

    def get_matrix(self, theta: Any, phi: Any) -> torch.Tensor:
        """Get the local unitary matrix acting on creation operators."""
        # correspond to: U a^+ U^+ = u^T @ a^+
        theta, phi = self.inputs_to_tensor([theta, phi])
        cos = torch.cos(theta / 2) + 0j
        sin = torch.sin(theta / 2) + 0j
        e_it = torch.exp(_times_i(theta) / 2)
        e_ip = torch.exp(_times_i(phi))
        mat = _times_i(e_it) * torch.stack([e_ip * sin, cos, e_ip * cos, -sin]).reshape(2, 2)
        if not self.phi_first:
            mat = mat.T
        return mat


class BeamSplitterTheta(BeamSplitter):
    r"""Beam Splitter with fixed :math:`\phi` at :math:`\pi/2`.

    **Matrix Representation:**

    .. math::

        U_{\text{BS}}(\theta) =
            \begin{pmatrix}
                 \cos\left(\theta\right) & i\sin\left(\theta\right) \\
                i\sin\left(\theta\right) &  \cos\left(\theta\right) \\
            \end{pmatrix}

    **Symplectic Transformation:**

    .. math::

        BS^\dagger(\theta)
        \begin{pmatrix}
            \hat{x}_1 \\
            \hat{x}_2 \\
            \hat{p}_1 \\
            \hat{p}_2 \\
        \end{pmatrix}
        BS(\theta) =
        \begin{pmatrix}
            \mathrm{Re}(U_{\text{BS}}) & -\mathrm{Im}(U_{\text{BS}}) \\
            \mathrm{Im}(U_{\text{BS}}) &  \mathrm{Re}(U_{\text{BS}}) \\
        \end{pmatrix}
        \begin{pmatrix}
            \hat{x}_1 \\
            \hat{x}_2 \\
            \hat{p}_1 \\
            \hat{p}_2 \\
        \end{pmatrix}

    Args:
        inputs: The parameter of the gate. Default: ``None``
        nmode: The number of modes that the quantum operation acts on. Default: 2
        wires: The indices of the modes that the quantum operation acts on. Default: ``None``
        cutoff: The Fock space truncation. Default: ``None``
        den_mat: Whether to use density matrix representation. Default: ``False``
        requires_grad: Whether the parameter is ``nn.Parameter`` or ``buffer``.
            Default: ``False`` (which means ``buffer``)
    """

    def __init__(
        self,
        inputs: Any = None,
        nmode: int = 2,
        wires: list[int] | None = None,
        cutoff: int | None = None,
        den_mat: bool = False,
        requires_grad: bool = False,
    ) -> None:
        super().__init__(
            inputs=inputs, nmode=nmode, wires=wires, cutoff=cutoff, den_mat=den_mat, requires_grad=requires_grad
        )
        self.npara = 1

    def init_para(self, inputs: Any = None) -> None:
        """Initialize the parameters."""
        if inputs is None:
            inputs = torch.rand(1)[0] * 2 * torch.pi
        elif isinstance(inputs, (list, tuple)) and len(inputs) == 1 and isinstance(inputs[0], torch.Tensor):
            # A delay passes a one-element slice. Keep its buffer shape and the original autograd graph.
            inputs = inputs[0].reshape(1)
        theta = _as_real_tensor(inputs)
        phi = theta.new_tensor(torch.pi / 2)
        if self.requires_grad:
            self.theta = nn.Parameter(theta)
        else:
            self.register_buffer('theta', theta)
        self.register_buffer('phi', phi)
        self.update_matrix()
        self.update_transform_xp()


class BeamSplitterPhi(BeamSplitter):
    r"""Beam Splitter with fixed :math:`\theta` at :math:`\pi/4`.

    **Matrix Representation:**

    .. math::

        U_{\text{BS}}(\phi) =
            \begin{pmatrix}
                \frac{\sqrt{2}}{2} & -\frac{\sqrt{2}}{2}e^{-i\phi} \\
                \frac{\sqrt{2}}{2}e^{i\phi}  &  \frac{\sqrt{2}}{2} \\
            \end{pmatrix}

    **Symplectic Transformation:**

    .. math::

        BS^\dagger(\phi)
        \begin{pmatrix}
            \hat{x}_1 \\
            \hat{x}_2 \\
            \hat{p}_1 \\
            \hat{p}_2 \\
        \end{pmatrix}
        BS(\phi) =
        \begin{pmatrix}
            \mathrm{Re}(U_{\text{BS}}) & -\mathrm{Im}(U_{\text{BS}}) \\
            \mathrm{Im}(U_{\text{BS}}) &  \mathrm{Re}(U_{\text{BS}}) \\
        \end{pmatrix}
        \begin{pmatrix}
            \hat{x}_1 \\
            \hat{x}_2 \\
            \hat{p}_1 \\
            \hat{p}_2 \\
        \end{pmatrix}

    Args:
        inputs: The parameter of the gate. Default: ``None``
        nmode: The number of modes that the quantum operation acts on. Default: 2
        wires: The indices of the modes that the quantum operation acts on. Default: ``None``
        cutoff: The Fock space truncation. Default: ``None``
        den_mat: Whether to use density matrix representation. Default: ``False``
        requires_grad: Whether the parameter is ``nn.Parameter`` or ``buffer``.
            Default: ``False`` (which means ``buffer``)
    """

    def __init__(
        self,
        inputs: Any = None,
        nmode: int = 2,
        wires: list[int] | None = None,
        cutoff: int | None = None,
        den_mat: bool = False,
        requires_grad: bool = False,
    ) -> None:
        super().__init__(
            inputs=inputs, nmode=nmode, wires=wires, cutoff=cutoff, den_mat=den_mat, requires_grad=requires_grad
        )
        self.npara = 1

    def init_para(self, inputs: Any = None) -> None:
        """Initialize the parameters."""
        if inputs is None:
            inputs = torch.rand(1)[0] * 2 * torch.pi
        elif isinstance(inputs, (list, tuple)) and len(inputs) == 1:
            inputs = inputs[0]
        phi = _as_real_tensor(inputs)
        theta = torch.full_like(phi, torch.pi / 4)
        if self.requires_grad:
            self.phi = nn.Parameter(phi)
        else:
            self.register_buffer('phi', phi)
        self.register_buffer('theta', theta)
        self.update_matrix()
        self.update_transform_xp()


class BeamSplitterSingle(BeamSplitter):
    r"""Beam Splitter with a single parameter.

    **Matrix Representation:**

    .. math::

        \newcommand{\th}{\frac{\theta}{2}}

        U_{\text{BS-Rx}}(\theta) =
            \begin{pmatrix}
                 \cos\left(\th\right) & i\sin\left(\th\right) \\
                i\sin\left(\th\right) &  \cos\left(\th\right) \\
            \end{pmatrix}

    .. math::

        \newcommand{\th}{\frac{\theta}{2}}

        U_{\text{BS-Ry}}(\theta) =
            \begin{pmatrix}
                \cos\left(\th\right) & -\sin\left(\th\right) \\
                \sin\left(\th\right) &  \cos\left(\th\right) \\
            \end{pmatrix}

    .. math::

        \newcommand{\th}{\frac{\theta}{2}}

        U_{\text{BS-H}}(\theta) =
            \begin{pmatrix}
                \cos\left(\th\right) &  \sin\left(\th\right) \\
                \sin\left(\th\right) & -\cos\left(\th\right) \\
            \end{pmatrix}

    **Symplectic Transformation:**

    .. math::

        BS^\dagger(\theta)
        \begin{pmatrix}
            \hat{x}_1 \\
            \hat{x}_2 \\
            \hat{p}_1 \\
            \hat{p}_2 \\
        \end{pmatrix}
        BS(\theta) =
        \begin{pmatrix}
            \mathrm{Re}(U_{\text{BS}}) & -\mathrm{Im}(U_{\text{BS}}) \\
            \mathrm{Im}(U_{\text{BS}}) &  \mathrm{Re}(U_{\text{BS}}) \\
        \end{pmatrix}
        \begin{pmatrix}
            \hat{x}_1 \\
            \hat{x}_2 \\
            \hat{p}_1 \\
            \hat{p}_2 \\
        \end{pmatrix}

    Args:
        inputs: The parameter of the gate. Default: ``None``
        nmode: The number of modes that the quantum operation acts on. Default: 2
        wires: The indices of the modes that the quantum operation acts on. Default: ``None``
        cutoff: The Fock space truncation. Default: ``None``
        den_mat: Whether to use density matrix representation. Default: ``False``
        convention: The convention of the type of the beam splitter, including ``'rx'``, ``'ry'`` and ``'h'``.
            Default: ``'rx'``
        requires_grad: Whether the parameter is ``nn.Parameter`` or ``buffer``.
            Default: ``False`` (which means ``buffer``)
    """

    def __init__(
        self,
        inputs: Any = None,
        nmode: int = 2,
        wires: list[int] | None = None,
        cutoff: int | None = None,
        den_mat: bool = False,
        convention: str = 'rx',
        requires_grad: bool = False,
    ) -> None:
        self.convention = convention
        super().__init__(
            inputs=inputs, nmode=nmode, wires=wires, cutoff=cutoff, den_mat=den_mat, requires_grad=requires_grad
        )
        self.npara = 1

    def inputs_to_tensor(self, inputs: Any = None) -> torch.Tensor:
        """Convert inputs to torch.Tensor."""
        while isinstance(inputs, list):
            inputs = inputs[0]
        if inputs is None:
            inputs = torch.rand(1)[0] * 4 * torch.pi
        return _as_real_tensor(inputs)

    def get_matrix(self, theta: Any) -> torch.Tensor:
        """Get the local unitary matrix acting on creation operators."""
        # correspond to: U a^+ U^+ = u^T @ a^+
        theta = self.inputs_to_tensor(theta)
        if self.convention == 'h':
            cos, sin = _coupling_fields(theta)
            return torch.stack([cos, sin, sin, -cos]).reshape(2, 2) + 0j
        cos = torch.cos(theta / 2) + 0j
        sin = torch.sin(theta / 2) + 0j
        if self.convention == 'rx':
            i_sin = _times_i(sin)
            return torch.stack([cos, i_sin, i_sin, cos]).reshape(2, 2)
        elif self.convention == 'ry':
            return torch.stack([cos, -sin, sin, cos]).reshape(2, 2)

    def update_matrix(self) -> torch.Tensor:
        """Update the local unitary matrix acting on creation operators."""
        matrix = self.get_matrix(self.theta)
        self.matrix = matrix.detach()
        return matrix

    def get_transform_xp(self, theta: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """Get the local affine symplectic transformation acting on quadrature operators in ``xxpp`` order."""
        theta = self.inputs_to_tensor(theta)
        matrix = self.get_matrix(theta)
        # correspond to: U a^+ U^+ = u^T @ a^+ and U^+ a U = u @ a
        # correspond to: U a U^+ = (u^*)^T @ a and U^+ a^+ U = u^* @ a^+
        matrix_xp = torch.cat(
            [torch.cat([matrix.real, -matrix.imag], dim=-1), torch.cat([matrix.imag, matrix.real], dim=-1)], dim=-2
        ).reshape(4, 4)
        vector_xp = torch.zeros(4, 1, dtype=theta.dtype, device=theta.device)
        return matrix_xp, vector_xp

    def update_transform_xp(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Update the local affine symplectic transformation acting on quadrature operators in ``xxpp`` order."""
        matrix_xp, vector_xp = self.get_transform_xp(self.theta)
        self.matrix_xp = matrix_xp.detach()
        self.vector_xp = vector_xp.detach()
        return matrix_xp, vector_xp

    def init_para(self, inputs: Any = None) -> None:
        """Initialize the parameters."""
        theta = self.inputs_to_tensor(inputs)
        if self.requires_grad:
            self.theta = nn.Parameter(theta)
        else:
            self.register_buffer('theta', theta)
        self.update_matrix()
        self.update_transform_xp()

    def extra_repr(self) -> str:
        return f'wires={self.wires}, theta={self.theta.item()}, convention={self.convention}'


class UAnyGate(Gate):
    """Arbitrary unitary gate.

    Args:
        unitary: Any given unitary matrix.
        nmode: The number of modes that the quantum operation acts on. Default: 1
        wires: The indices of the modes that the quantum operation acts on. Default: ``None``
        minmax: The minimum and maximum indices of the modes that the quantum
            operation acts on. Only valid when ``wires`` is ``None``. Default: ``None``
        cutoff: The Fock space truncation. Default: ``None``
        den_mat: Whether to use density matrix representation. Default: ``False``
        name: The name of the gate. Default: ``'UAnyGate'``
    """

    def __init__(
        self,
        unitary: Any,
        nmode: int = 1,
        wires: list[int] | None = None,
        minmax: list[int] | None = None,
        cutoff: int | None = None,
        den_mat: bool = False,
        name: str = 'UAnyGate',
    ) -> None:
        self.nmode = nmode
        if wires is None:
            if minmax is None:
                minmax = [0, nmode - 1]
            self._check_minmax(minmax)
            wires = list(range(minmax[0], minmax[1] + 1))
        super().__init__(name=name, nmode=nmode, wires=wires, cutoff=cutoff, den_mat=den_mat)
        self.minmax = [min(self.wires), max(self.wires)]
        if not isinstance(unitary, torch.Tensor):
            unitary = torch.tensor(unitary, dtype=_default_complex_dtype()).reshape(-1, len(self.wires))
        assert unitary.dtype in (torch.cfloat, torch.cdouble)
        assert unitary.shape[0] == len(self.wires), 'Please check wires'
        assert is_unitary(unitary), 'Please check the unitary matrix'
        self.register_buffer('matrix', unitary)
        self.register_buffer('matrix_state', None)

    def _apply(self, fn: Any) -> 'UAnyGate':
        tensors_dict = {}
        none_dict = {}
        names = ['matrix', 'matrix_state']
        for name in names:
            tensor = self._buffers.pop(name)
            if tensor is None:
                none_dict[name] = tensor
            else:
                tensors_dict[name] = tensor
        super()._apply(fn)
        corrected = apply_complex_fix(fn, tensors_dict)
        for key, value in corrected.items():
            self.register_buffer(key, value)
        for key, value in none_dict.items():
            self.register_buffer(key, value)
        return self

    def get_matrix_state(self, matrix: torch.Tensor) -> torch.Tensor:
        """Get the local transformation matrix acting on Fock state tensors.

        See https://arxiv.org/pdf/2004.11002.pdf Eq.(71)
        """
        nt = len(self.wires)
        sqrt = torch.sqrt(torch.arange(self.cutoff, dtype=matrix.real.dtype, device=matrix.device))
        tran_mat = matrix.new_zeros([self.cutoff] * 2 * nt)
        tran_mat[tuple([0] * 2 * nt)] = 1.0
        for rank in range(nt + 1, 2 * nt + 1):
            col_num = rank - nt - 1
            matrix_j = matrix[:, col_num]
            # all combinations of the first `rank-1` modes
            combs = itertools.product(range(self.cutoff), repeat=rank - 1)
            for modes in combs:
                mode_out = modes[:nt]
                mode_in_part = modes[nt:]
                # number of photons for the last nonzero mode
                in_rest = sum(mode_out) - sum(mode_in_part)
                if 0 < in_rest < self.cutoff:
                    state = list(modes) + [in_rest] + [0] * (2 * nt - rank)
                    sum_tmp = 0
                    for i in range(nt):
                        state_pre = copy.deepcopy(state)
                        state_pre[i] = state_pre[i] - 1
                        state_pre[len(modes)] = state_pre[len(modes)] - 1
                        sum_tmp += matrix_j[i] * sqrt[modes[i]] * tran_mat[tuple(state_pre)].clone()
                    tran_mat[tuple(state)] = sum_tmp / sqrt[in_rest]
        return tran_mat

    def update_matrix_state(self) -> torch.Tensor:
        """Update the local transformation matrix acting on Fock state tensors."""
        if self.matrix_state is None:
            matrix = self.update_matrix()
            tran_mat = self.get_matrix_state(matrix)
            self.register_buffer('matrix_state', tran_mat)
        else:
            tran_mat = self.matrix_state
        return tran_mat

    def get_transform_xp(self, matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Get the local affine symplectic transformation acting on quadrature operators in ``xxpp`` order."""
        # correspond to: U a^+ U^+ = u^T @ a^+ and U^+ a U = u @ a
        # correspond to: U a U^+ = (u^*)^T @ a and U^+ a^+ U = u^* @ a^+
        n = len(self.wires)
        matrix_xp = torch.cat(
            [torch.cat([matrix.real, -matrix.imag], dim=-1), torch.cat([matrix.imag, matrix.real], dim=-1)], dim=-2
        ).reshape(2 * n, 2 * n)
        vector_xp = torch.zeros(2 * n, 1, dtype=matrix.real.dtype, device=matrix.real.device)
        return matrix_xp, vector_xp

    def update_transform_xp(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Update the local affine symplectic transformation acting on quadrature operators in ``xxpp`` order."""
        matrix_xp, vector_xp = self.get_transform_xp(self.matrix)
        self.matrix_xp = matrix_xp.detach()
        self.vector_xp = vector_xp.detach()
        return matrix_xp, vector_xp

    def get_bargmann(self) -> BargmannPolyExp:
        """Get the Bargmann representation of the gate."""
        return passive_bargmann(self.update_matrix())


class Squeezing(SingleGate):
    r"""Squeezing gate.

    **Symplectic Transformation:**

    .. math::

        S^\dagger(r, \theta)
        \begin{pmatrix}
            \hat{x} \\
            \hat{p} \\
        \end{pmatrix}
        S(r, \theta) =
        \begin{pmatrix}
            \cosh r - \sinh r \cos\theta & -\sinh r \sin\theta \\
            -\sinh r \sin\theta & \cosh r + \sinh r \cos\theta \\
        \end{pmatrix}
        \begin{pmatrix}
            \hat{x} \\
            \hat{p} \\
        \end{pmatrix}

    Args:
        inputs: The parameters of the gate (:math:`r` and :math:`\theta`). Default: ``None``
        nmode: The number of modes that the quantum operation acts on. Default: 1
        wires: The indices of the modes that the quantum operation acts on. Default: ``None``
        cutoff: The Fock space truncation. Default: ``None``
        den_mat: Whether to use density matrix representation. Default: ``False``
        requires_grad: Whether the parameters are ``nn.Parameter`` or ``buffer``.
            Default: ``False`` (which means ``buffer``)
    """

    def __init__(
        self,
        inputs: Any = None,
        nmode: int = 1,
        wires: int | list[int] | None = None,
        cutoff: int | None = None,
        den_mat: bool = False,
        requires_grad: bool = False,
    ) -> None:
        super().__init__(
            name='Squeezing',
            inputs=inputs,
            nmode=nmode,
            wires=wires,
            cutoff=cutoff,
            den_mat=den_mat,
            requires_grad=requires_grad,
        )
        self.npara = 2

    def inputs_to_tensor(self, inputs: Any = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert inputs to torch.Tensor."""
        if inputs is None:
            r = torch.rand(1)[0]
            theta = torch.rand(1)[0] * 2 * torch.pi
        else:
            r = inputs[0]
            theta = inputs[1]
        return _as_real_tensor(r), _as_real_tensor(theta)

    def get_matrix(self, r: Any, theta: Any) -> torch.Tensor:
        """Get the local symplectic matrix acting on annihilation and creation operators."""
        # correspond to: U^+ (a a^+) U = s @ (a a^+)
        r, theta = self.inputs_to_tensor([r, theta])
        ch = torch.cosh(r) + 0j
        sh = torch.sinh(r) + 0j
        e_it = torch.exp(1j * theta)
        e_m_it = torch.exp(-1j * theta)
        return torch.stack([ch, -e_it * sh, -e_m_it * sh, ch]).reshape(2, 2)

    def update_matrix(self) -> torch.Tensor:
        """Update the local symplectic matrix acting on annihilation and creation operators."""
        matrix = self.get_matrix(self.r, self.theta)
        self.matrix = matrix.detach()
        return matrix

    def get_matrix_state(self, r: Any, theta: Any) -> torch.Tensor:
        """Get the local transformation matrix acting on Fock state tensors.

        See https://arxiv.org/pdf/2004.11002.pdf Eq.(51) and Eq.(52)
        """
        r, theta = self.inputs_to_tensor([r, theta])
        sqrt = torch.sqrt(torch.arange(self.cutoff, dtype=r.dtype, device=r.device))
        sech = 1 / torch.cosh(r)
        phase = _times_i(theta)
        e_it_tanh = torch.exp(phase) * torch.tanh(r)
        e_m_it_tanh = torch.exp(-phase) * torch.tanh(r)
        tran_mat = e_it_tanh.new_zeros([self.cutoff] * 2)
        tran_mat[0, 0] = torch.sqrt(sech)
        # rank 1
        for m in range(1, self.cutoff - 1, 2):
            tran_mat[m + 1, 0] = -sqrt[m] / sqrt[m + 1] * e_it_tanh * tran_mat[m - 1, 0].clone()
        # rank 2
        for m in range(self.cutoff):
            for n in range(self.cutoff - 1):
                if (m + n) % 2 == 1:
                    tran_mat[m, n + 1] = (
                        sqrt[m] / sqrt[n + 1] * sech * tran_mat[m - 1, n].clone()
                        + sqrt[n] / sqrt[n + 1] * e_m_it_tanh * tran_mat[m, n - 1].clone()
                    )
        return tran_mat

    def update_matrix_state(self) -> torch.Tensor:
        """Update the local transformation matrix acting on Fock state tensors."""
        return self.get_matrix_state(self.r, self.theta)

    def get_transform_xp(self, r: Any, theta: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """Get the local affine symplectic transformation acting on quadrature operators in ``xxpp`` order."""
        r, theta = self.inputs_to_tensor([r, theta])
        ch = torch.cosh(r)
        sh = torch.sinh(r)
        cos = torch.cos(theta)
        sin = torch.sin(theta)
        matrix_xp = torch.stack([ch - sh * cos, -sh * sin, -sh * sin, ch + sh * cos]).reshape(2, 2)
        vector_xp = torch.zeros(2, 1, dtype=r.dtype, device=r.device)
        return matrix_xp, vector_xp

    def update_transform_xp(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Update the local affine symplectic transformation acting on quadrature operators in ``xxpp`` order."""
        matrix_xp, vector_xp = self.get_transform_xp(self.r, self.theta)
        self.matrix_xp = matrix_xp.detach()
        self.vector_xp = vector_xp.detach()
        return matrix_xp, vector_xp

    def get_bargmann(self) -> BargmannPolyExp:
        r"""Get the Bargmann representation of the gate.

        The output variable ``z`` precedes the input variable ``w``:

        .. math::

            K(z,w) = \frac{1}{\sqrt{\cosh r}}\,
                \exp\!\left[
                    -\frac{e^{i\theta}\tanh r}{2}\,z^2
                    + \operatorname{sech}r\,zw
                    + \frac{e^{-i\theta}\tanh r}{2}\,w^2
                \right].
        """
        r, theta = self.inputs_to_tensor([self.r, self.theta])
        phase = torch.exp(_times_i(theta))
        tanh = torch.tanh(r) + 0j
        sech = 1 / torch.cosh(r) + 0j
        mat_a = torch.stack([-phase * tanh, sech, sech, tanh / phase]).reshape(2, 2)
        return _gaussian_bargmann(mat_a, mat_a.new_zeros(2), torch.cosh(r) ** -0.5)

    def init_para(self, inputs: Any = None) -> None:
        """Initialize the parameters."""
        r, theta = self.inputs_to_tensor(inputs)
        if self.requires_grad:
            self.r = nn.Parameter(r)
            self.theta = nn.Parameter(theta)
        else:
            self.register_buffer('r', r)
            self.register_buffer('theta', theta)
        self.update_matrix()
        self.update_transform_xp()

    def extra_repr(self) -> str:
        return f'wires={self.wires}, r={self.r.item()}, theta={self.theta.item()}'


class Squeezing2(DoubleGate):
    r"""Two-mode Squeezing gate.

    **Symplectic Transformation:**

    .. math::

        S_2^\dagger(r, \theta)
        \begin{pmatrix}
            \hat{x}_1 \\
            \hat{x}_2 \\
            \hat{p}_1 \\
            \hat{p}_2 \\
        \end{pmatrix}
        S_2(r, \theta) =
        \begin{pmatrix}
            \cosh r & \cos\theta\sinh r & 0 & \sin\theta\sinh r  \\
            \cos\theta\sinh r & \cosh r & \sin\theta\sinh r & 0  \\
            0 & \sin\theta\sinh r & \cosh r & -\cos\theta\sinh r \\
            \sin\theta\sinh r & 0 & -\cos\theta\sinh r & \cosh r \\
        \end{pmatrix}
        \begin{pmatrix}
            \hat{x}_1 \\
            \hat{x}_2 \\
            \hat{p}_1 \\
            \hat{p}_2 \\
        \end{pmatrix}

    Args:
        inputs: The parameters of the gate (:math:`r` and :math:`\theta`). Default: ``None``
        nmode: The number of modes that the quantum operation acts on. Default: 2
        wires: The indices of the modes that the quantum operation acts on. Default: ``None``
        cutoff: The Fock space truncation. Default: ``None``
        den_mat: Whether to use density matrix representation. Default: ``False``
        requires_grad: Whether the parameters are ``nn.Parameter`` or ``buffer``.
            Default: ``False`` (which means ``buffer``)
    """

    def __init__(
        self,
        inputs: Any = None,
        nmode: int = 2,
        wires: list[int] | None = None,
        cutoff: int | None = None,
        den_mat: bool = False,
        requires_grad: bool = False,
    ) -> None:
        super().__init__(
            name='Squeezing2',
            inputs=inputs,
            nmode=nmode,
            wires=wires,
            cutoff=cutoff,
            den_mat=den_mat,
            requires_grad=requires_grad,
        )
        self.npara = 2

    def inputs_to_tensor(self, inputs: Any = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert inputs to torch.Tensor."""
        if inputs is None:
            r = torch.rand(1)[0]
            theta = torch.rand(1)[0] * 2 * torch.pi
        else:
            r = inputs[0]
            theta = inputs[1]
        return _as_real_tensor(r), _as_real_tensor(theta)

    def get_matrix(self, r: Any, theta: Any) -> torch.Tensor:
        """Get the local symplectic matrix acting on annihilation and creation operators."""
        # correspond to: U^+ (a a^+) U = s @ (a a^+)
        r, theta = self.inputs_to_tensor([r, theta])
        ch = torch.cosh(r)
        sh = torch.sinh(r)
        e_sh = torch.exp(1j * theta) * sh
        e_m_sh = torch.exp(-1j * theta) * sh
        m1 = torch.stack([ch, ch, ch, ch]).reshape(-1).diag_embed().reshape(4, 4)
        m2 = torch.stack([e_sh, e_sh, e_m_sh, e_m_sh]).reshape(-1).diag_embed().fliplr().reshape(4, 4)
        return m1 + m2

    def update_matrix(self) -> torch.Tensor:
        """Update the local symplectic matrix acting on annihilation and creation operators."""
        matrix = self.get_matrix(self.r, self.theta)
        self.matrix = matrix.detach()
        return matrix

    def get_matrix_state(self, r: Any, theta: Any) -> torch.Tensor:
        """Get the local transformation matrix acting on Fock state tensors.

        See https://arxiv.org/pdf/2004.11002.pdf Eq.(64-67)
        """
        r, theta = self.inputs_to_tensor([r, theta])
        sqrt = torch.sqrt(torch.arange(self.cutoff, dtype=r.dtype, device=r.device))
        sech = 1 / torch.cosh(r)
        phase = _times_i(theta)
        e_it_tanh = torch.exp(phase) * torch.tanh(r)
        e_m_it_tanh = torch.exp(-phase) * torch.tanh(r)
        tran_mat = e_it_tanh.new_zeros([self.cutoff] * 4)
        tran_mat[0, 0, 0, 0] = sech
        # rank 2
        for n in range(1, self.cutoff):
            tran_mat[n, n, 0, 0] = e_it_tanh * tran_mat[n - 1, n - 1, 0, 0].clone()
        # rank 3
        for m in range(1, self.cutoff):
            for n in range(m):
                p = m - n
                if p < self.cutoff:
                    tran_mat[m, n, p, 0] = sech * sqrt[m] / sqrt[p] * tran_mat[m - 1, n, p - 1, 0].clone()
        # rank 4
        for m in range(self.cutoff):
            for n in range(self.cutoff):
                for p in range(self.cutoff):
                    q = p - (m - n)
                    if 0 < q < self.cutoff:
                        tran_mat[m, n, p, q] = (
                            sech * sqrt[n] / sqrt[q] * tran_mat[m, n - 1, p, q - 1].clone()
                            - e_m_it_tanh * sqrt[p] / sqrt[q] * tran_mat[m, n, p - 1, q - 1].clone()
                        )
        return tran_mat

    def update_matrix_state(self) -> torch.Tensor:
        """Update the local transformation matrix acting on Fock state tensors."""
        return self.get_matrix_state(self.r, self.theta)

    def get_transform_xp(self, r: Any, theta: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """Get the local affine symplectic transformation acting on quadrature operators in ``xxpp`` order."""
        r, theta = self.inputs_to_tensor([r, theta])
        ch = torch.cosh(r)
        sh = torch.sinh(r)
        cos_sh = torch.cos(theta) * sh
        sin_sh = torch.sin(theta) * sh
        m1 = torch.stack([ch, ch, ch, ch]).reshape(-1).diag_embed().reshape(4, 4)
        m2 = torch.stack([sin_sh, sin_sh, sin_sh, sin_sh]).reshape(-1).diag_embed().fliplr().reshape(4, 4)
        m3 = (torch.eye(2, dtype=r.dtype, device=r.device) * cos_sh).fliplr().reshape(2, 2)
        matrix_xp = m1 + m2 + torch.block_diag(m3, -m3)
        vector_xp = torch.zeros(4, 1, dtype=r.dtype, device=r.device)
        return matrix_xp, vector_xp

    def update_transform_xp(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Update the local affine symplectic transformation acting on quadrature operators in ``xxpp`` order."""
        matrix_xp, vector_xp = self.get_transform_xp(self.r, self.theta)
        self.matrix_xp = matrix_xp.detach()
        self.vector_xp = vector_xp.detach()
        return matrix_xp, vector_xp

    def get_bargmann(self) -> BargmannPolyExp:
        r"""Get the Bargmann representation of the gate.

        Output variables precede input variables, in order ``(z1, z2, w1, w2)``:

        .. math::

            K = \operatorname{sech}r\,
                \exp\!\left[
                    e^{i\theta}\tanh r\,z_1 z_2
                    + \operatorname{sech}r\,(z_1 w_1 + z_2 w_2)
                    - e^{-i\theta}\tanh r\,w_1 w_2
                \right].
        """
        r, theta = self.inputs_to_tensor([self.r, self.theta])
        phase = torch.exp(_times_i(theta))
        tanh = torch.tanh(r) + 0j
        sech = 1 / torch.cosh(r) + 0j
        zero = torch.zeros_like(sech)
        zz, ww = phase * tanh, -tanh / phase
        mat_a = torch.stack(
            [
                zero,
                zz,
                sech,
                zero,
                zz,
                zero,
                zero,
                sech,
                sech,
                zero,
                zero,
                ww,
                zero,
                sech,
                ww,
                zero,
            ]
        ).reshape(4, 4)
        return _gaussian_bargmann(mat_a, mat_a.new_zeros(4), sech)

    def init_para(self, inputs: Any = None) -> None:
        """Initialize the parameters."""
        r, theta = self.inputs_to_tensor(inputs)
        if self.requires_grad:
            self.r = nn.Parameter(r)
            self.theta = nn.Parameter(theta)
        else:
            self.register_buffer('r', r)
            self.register_buffer('theta', theta)
        self.update_matrix()
        self.update_transform_xp()

    def extra_repr(self) -> str:
        return f'wires={self.wires}, r={self.r.item()}, theta={self.theta.item()}'


class Displacement(SingleGate):
    r"""Displacement gate.

    **Symplectic Transformation:**

    .. math::

        D^\dagger(r, \theta)
        \begin{pmatrix}
            \hat{x} \\
            \hat{p} \\
        \end{pmatrix}
        D(r, \theta) =
        \begin{pmatrix}
            \hat{x} \\
            \hat{p} \\
        \end{pmatrix} + \frac{\sqrt{\hbar}}{\kappa}
        \begin{pmatrix}
            r\cos\theta \\
            r\sin\theta \\
        \end{pmatrix}

    Args:
        inputs: The parameters of the gate (:math:`r` and :math:`\theta`). Default: ``None``
        nmode: The number of modes that the quantum operation acts on. Default: 1
        wires: The indices of the modes that the quantum operation acts on. Default: ``None``
        cutoff: The Fock space truncation. Default: ``None``
        den_mat: Whether to use density matrix representation. Default: ``False``
        requires_grad: Whether the parameters are ``nn.Parameter`` or ``buffer``.
            Default: ``False`` (which means ``buffer``)
    """

    def __init__(
        self,
        inputs: Any = None,
        nmode: int = 1,
        wires: int | list[int] | None = None,
        cutoff: int | None = None,
        den_mat: bool = False,
        requires_grad: bool = False,
    ) -> None:
        super().__init__(
            name='Displacement',
            inputs=inputs,
            nmode=nmode,
            wires=wires,
            cutoff=cutoff,
            den_mat=den_mat,
            requires_grad=requires_grad,
        )
        self.npara = 2

    def inputs_to_tensor(self, inputs: Any = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert inputs to torch.Tensor."""
        if inputs is None:
            r = torch.rand(1)[0]
            theta = torch.rand(1)[0] * 2 * torch.pi
        else:
            r = inputs[0]
            theta = inputs[1]
        return _as_real_tensor(r), _as_real_tensor(theta)

    def get_matrix(self, r: Any, theta: Any) -> torch.Tensor:
        """Get the local symplectic unitary matrix acting on annihilation and creation operators."""
        # correspond to: U^+ (a a^+) U = s @ (a a^+)
        r, theta = self.inputs_to_tensor([r, theta])
        return torch.eye(2, dtype=r.dtype, device=r.device) + 0j

    def update_matrix(self) -> torch.Tensor:
        """Update the local symplectic unitary matrix acting on annihilation and creation operators."""
        matrix = self.get_matrix(self.r, self.theta)
        self.matrix = matrix.detach()
        return matrix

    def get_matrix_state(self, r: Any, theta: Any) -> torch.Tensor:
        """Get the local transformation matrix acting on Fock state tensors.

        See https://arxiv.org/pdf/2004.11002.pdf Eq.(57) and Eq.(58)
        """
        r, theta = self.inputs_to_tensor([r, theta])
        sqrt = torch.sqrt(torch.arange(self.cutoff, dtype=r.dtype, device=r.device))
        phase = _times_i(theta)
        alpha = r * torch.exp(phase)
        alpha_c = r * torch.exp(-phase)
        tran_mat = alpha.new_zeros([self.cutoff] * 2)
        tran_mat[0, 0] = torch.exp(-(r**2) / 2)
        # rank 1
        for m in range(self.cutoff - 1):
            tran_mat[m + 1, 0] = alpha / sqrt[m + 1] * tran_mat[m, 0].clone()
        # rank 2
        for m in range(self.cutoff):
            for n in range(self.cutoff - 1):
                tran_mat[m, n + 1] = (
                    -alpha_c / sqrt[n + 1] * tran_mat[m, n].clone() + sqrt[m] / sqrt[n + 1] * tran_mat[m - 1, n].clone()
                )
        return tran_mat

    def update_matrix_state(self) -> torch.Tensor:
        """Update the local transformation matrix acting on Fock state tensors."""
        return self.get_matrix_state(self.r, self.theta)

    def get_transform_xp(self, r: Any, theta: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """Get the local affine symplectic transformation acting on quadrature operators in ``xxpp`` order."""
        r, theta = self.inputs_to_tensor([r, theta])
        cos = torch.cos(theta)
        sin = torch.sin(theta)
        matrix_xp = torch.eye(2, dtype=r.dtype, device=r.device)
        vector_xp = torch.stack([r * cos, r * sin]).reshape(2, 1) * dqp.hbar**0.5 / dqp.kappa
        return matrix_xp, vector_xp

    def update_transform_xp(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Update the local affine symplectic transformation acting on quadrature operators in ``xxpp`` order."""
        matrix_xp, vector_xp = self.get_transform_xp(self.r, self.theta)
        self.matrix_xp = matrix_xp.detach()
        self.vector_xp = vector_xp.detach()
        return matrix_xp, vector_xp

    def get_bargmann(self) -> BargmannPolyExp:
        r"""Get the Bargmann representation of the gate.

        The displacement is :math:`\alpha = r e^{i\theta}`.
        The output variable ``z`` precedes the input variable ``w``:

        .. math::

            K(z,w) = e^{-|\alpha|^2/2}\,
                \exp\!\left(\alpha z - \bar\alpha w + zw\right).
        """
        r, theta = self.inputs_to_tensor([self.r, self.theta])
        alpha = r * torch.exp(_times_i(theta))
        zero, one = torch.zeros_like(alpha), torch.ones_like(alpha)
        mat_a = torch.stack([zero, one, one, zero]).reshape(2, 2)
        vec_b = torch.stack([alpha, -alpha.conj()])
        # A smooth squared modulus retains the displacement derivative at the vacuum.
        coeff_c = torch.exp(-(alpha.real**2 + alpha.imag**2) / 2)
        return _gaussian_bargmann(mat_a, vec_b, coeff_c)

    def init_para(self, inputs: Any = None) -> None:
        """Initialize the parameters."""
        r, theta = self.inputs_to_tensor(inputs)
        if self.requires_grad:
            self.r = nn.Parameter(r)
            self.theta = nn.Parameter(theta)
        else:
            self.register_buffer('r', r)
            self.register_buffer('theta', theta)
        self.update_matrix()
        self.update_transform_xp()

    def extra_repr(self) -> str:
        return f'wires={self.wires}, r={self.r.item()}, theta={self.theta.item()}'


class DisplacementPosition(Displacement):
    r"""Position Displacement gate.

    **Symplectic Transformation:**

    .. math::
        X^\dagger(x)
        \begin{pmatrix}
            \hat{x} \\
            \hat{p} \\
        \end{pmatrix}
        X(x) =
        \begin{pmatrix}
            \hat{x} \\
            \hat{p} \\
        \end{pmatrix} +
        \begin{pmatrix}
            x \\
            0 \\
        \end{pmatrix}

    Args:
        inputs: The parameter of the gate. Default: ``None``
        nmode: The number of modes that the quantum operation acts on. Default: 1
        wires: The indices of the modes that the quantum operation acts on. Default: ``None``
        cutoff: The Fock space truncation. Default: ``None``
        den_mat: Whether to use density matrix representation. Default: ``False``
        requires_grad: Whether the parameter is ``nn.Parameter`` or ``buffer``.
            Default: ``False`` (which means ``buffer``)
    """

    def __init__(
        self,
        inputs: Any = None,
        nmode: int = 1,
        wires: int | list[int] | None = None,
        cutoff: int | None = None,
        den_mat: bool = False,
        requires_grad: bool = False,
    ) -> None:
        super().__init__(
            inputs=inputs, nmode=nmode, wires=wires, cutoff=cutoff, den_mat=den_mat, requires_grad=requires_grad
        )
        self.name = 'DisplacementPosition'
        self.npara = 1

    def init_para(self, inputs: Any = None) -> None:
        """Initialize the parameters."""
        if inputs is None:
            inputs = torch.rand(1)[0] * 2 - 1
        inputs = inputs * dqp.kappa / dqp.hbar**0.5
        r = _as_real_tensor(inputs)
        theta = r.new_tensor(0)
        if self.requires_grad:
            self.r = nn.Parameter(r)
        else:
            self.register_buffer('r', r)
        self.register_buffer('theta', theta)
        self.update_matrix()
        self.update_transform_xp()


class DisplacementMomentum(Displacement):
    r"""Momentum Displacement gate.

    **Symplectic Transformation:**

    .. math::
        Z^\dagger(p)
        \begin{pmatrix}
            \hat{x} \\
            \hat{p} \\
        \end{pmatrix}
        Z(p) =
        \begin{pmatrix}
            \hat{x} \\
            \hat{p} \\
        \end{pmatrix} +
        \begin{pmatrix}
            0 \\
            p \\
        \end{pmatrix}

    Args:
        inputs: The parameter of the gate. Default: ``None``
        nmode: The number of modes that the quantum operation acts on. Default: 1
        wires: The indices of the modes that the quantum operation acts on. Default: ``None``
        cutoff: The Fock space truncation. Default: ``None``
        den_mat: Whether to use density matrix representation. Default: ``False``
        requires_grad: Whether the parameter is ``nn.Parameter`` or ``buffer``.
            Default: ``False`` (which means ``buffer``)
    """

    def __init__(
        self,
        inputs: Any = None,
        nmode: int = 1,
        wires: int | list[int] | None = None,
        cutoff: int | None = None,
        den_mat: bool = False,
        requires_grad: bool = False,
    ) -> None:
        super().__init__(
            inputs=inputs, nmode=nmode, wires=wires, cutoff=cutoff, den_mat=den_mat, requires_grad=requires_grad
        )
        self.name = 'DisplacementMomentum'
        self.npara = 1

    def init_para(self, inputs: Any = None) -> None:
        """Initialize the parameters."""
        if inputs is None:
            inputs = torch.rand(1)[0] * 2 - 1
        inputs = inputs * dqp.kappa / dqp.hbar**0.5
        r = _as_real_tensor(inputs)
        theta = r.new_tensor(torch.pi / 2)
        if self.requires_grad:
            self.r = nn.Parameter(r)
        else:
            self.register_buffer('r', r)
        self.register_buffer('theta', theta)
        self.update_matrix()
        self.update_transform_xp()


class QuadraticPhase(SingleGate):
    r"""Quadratic phase gate.

    **Operator Representation:**

    .. math::

        QP(s) = e^{i \frac{s}{2 \hbar} \hat{x}^2}

    **Symplectic Transformation:**

    .. math::

        QP^\dagger(s)
        \begin{pmatrix}
            \hat{a} \\
            \hat{a}^\dagger \\
        \end{pmatrix}
        QP(s) =
        \begin{pmatrix}
            1 + i \frac{s}{2} & i \frac{s}{2}     \\
            -i \frac{s}{2}    & 1 - i \frac{s}{2} \\
        \end{pmatrix}
        \begin{pmatrix}
            \hat{a} \\
            \hat{a}^\dagger \\
        \end{pmatrix}

    .. math::

        QP^\dagger(s)
        \begin{pmatrix}
            \hat{x} \\
            \hat{p} \\
        \end{pmatrix}
        QP(s) =
        \begin{pmatrix}
            1 & 0 \\
            s & 1 \\
        \end{pmatrix}
        \begin{pmatrix}
            \hat{x} \\
            \hat{p} \\
        \end{pmatrix}

    **Decomposition Representation:**

    .. math::

        QP(s) = PS(\theta) S(r e^{i \phi})

    where :math:`\cosh(r) = \sqrt{1 + (\frac{s}{2})^2}, \quad
    \tan(\theta) = \frac{s}{2}, \quad
    \phi = -\sign(s)\frac{\pi}{2} - \theta`.

    Args:
        inputs: The parameter of the gate. Default: ``None``
        nmode: The number of modes that the quantum operation acts on. Default: 1
        wires: The indices of the modes that the quantum operation acts on. Default: ``None``
        cutoff: The Fock space truncation. Default: ``None``
        den_mat: Whether to use density matrix representation. Default: ``False``
        requires_grad: Whether the parameters are ``nn.Parameter`` or ``buffer``.
            Default: ``False`` (which means ``buffer``)
    """

    def __init__(
        self,
        inputs: Any = None,
        nmode: int = 1,
        wires: int | list[int] | None = None,
        cutoff: int | None = None,
        den_mat: bool = False,
        requires_grad: bool = False,
    ) -> None:
        super().__init__(
            name='QuadraticPhase',
            inputs=inputs,
            nmode=nmode,
            wires=wires,
            cutoff=cutoff,
            den_mat=den_mat,
            requires_grad=requires_grad,
        )
        self.npara = 1

    def inputs_to_tensor(self, inputs: Any = None) -> torch.Tensor:
        """Convert inputs to torch.Tensor."""
        while isinstance(inputs, list):
            inputs = inputs[0]
        if inputs is None:
            inputs = torch.rand(1)[0]
        return _as_real_tensor(inputs)

    def get_matrix(self, s: Any) -> torch.Tensor:
        """Get the local symplectic matrix acting on annihilation and creation operators."""
        # correspond to: U^+ (a a^+) U = s @ (a a^+)
        s = self.inputs_to_tensor(s)
        x = 1j * s / 2
        return torch.stack([1 + x, x, -x, 1 - x]).reshape(2, 2)

    def update_matrix(self) -> torch.Tensor:
        """Update the local symplectic matrix acting on annihilation and creation operators."""
        matrix = self.get_matrix(self.s)
        self.matrix = matrix.detach()
        return matrix

    def get_matrix_state(self, s: Any) -> torch.Tensor:
        """Get the local transformation matrix acting on Fock state tensors."""
        s = self.inputs_to_tensor(s)
        r = torch.arccosh((1 + s**2 / 4) ** 0.5)
        theta = torch.arctan(s / 2)
        phi = -torch.sign(s) * torch.pi / 2 - theta
        mat_s = Squeezing([r, phi], cutoff=self.cutoff).update_matrix_state()
        mat_ps = PhaseShift(theta, cutoff=self.cutoff).update_matrix_state()
        return mat_ps @ mat_s

    def update_matrix_state(self) -> torch.Tensor:
        """Update the local transformation matrix acting on Fock state tensors."""
        return self.get_matrix_state(self.s)

    def get_transform_xp(self, s: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """Get the local affine symplectic transformation acting on quadrature operators in ``xxpp`` order."""
        s = self.inputs_to_tensor(s).reshape(-1)
        one = s.new_ones(1)
        zero = s.new_zeros(1)
        matrix_xp = torch.stack([one, zero, s, one]).reshape(2, 2)
        vector_xp = s.new_zeros(2, 1)
        return matrix_xp, vector_xp

    def update_transform_xp(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Update the local affine symplectic transformation acting on quadrature operators in ``xxpp`` order."""
        matrix_xp, vector_xp = self.get_transform_xp(self.s)
        self.matrix_xp = matrix_xp.detach()
        self.vector_xp = vector_xp.detach()
        return matrix_xp, vector_xp

    def get_bargmann(self) -> BargmannPolyExp:
        r"""Return the quadratic shear kernel with the positive vacuum amplitude of the Fock gate.

        For :math:`t=s/2` the output-input coupling is :math:`1/(1-it)`.
        Using the shear directly keeps the derivative finite at zero strength.
        """
        t = self.s / 2
        scale = (1 + t.square()).reciprocal()
        diagonal = -t.square() * scale + _times_i(t * scale)
        coupling = scale + _times_i(t * scale)
        mat_a = torch.stack([diagonal, coupling, coupling, diagonal]).reshape(2, 2)
        return _gaussian_bargmann(mat_a, mat_a.new_zeros(2), scale**0.25)

    def init_para(self, inputs: Any = None) -> None:
        """Initialize the parameters."""
        s = self.inputs_to_tensor(inputs)
        if self.requires_grad:
            self.s = nn.Parameter(s)
        else:
            self.register_buffer('s', s)
        self.update_matrix()
        self.update_transform_xp()

    def extra_repr(self) -> str:
        return f'wires={self.wires}, s={self.s.item()}'


def _controlled_bargmann(s: torch.Tensor, *, controlled_z: bool) -> BargmannPolyExp:
    r"""Return the two-mode shear kernel in output-input order.

    With Bogoliubov blocks U, V, the three independent blocks are
    :math:`V(U^*)^{-1}`, :math:`(U^\dagger)^{-1}` and :math:`-(U^*)^{-1}V^*`.
    Both gates have :math:`\det U=1+(s/2)^2`.
    """
    t = s / 2
    scale = (1 + t.square()).reciprocal()
    a, b = t * scale, t.square() * scale
    if controlled_z:
        x = _times_i(a)
        rows = [[-b, x, scale, x], [x, -b, x, scale], [scale, x, -b, x], [x, scale, x, -b]]
    else:
        rows = [[-b, a, scale, -a], [a, b, a, scale], [scale, a, -b, -a], [-a, scale, -a, b]]
    mat_a = torch.stack([torch.stack(row) for row in rows]).reshape(4, 4) + 0j
    kernel = _gaussian_bargmann(mat_a, mat_a.new_zeros(4), scale.sqrt())
    # A shear can push a distant GKP peak below the coefficient range.
    # Keep the contraction exponent separate until the state is read out.
    kernel.log_scale = kernel._term_scales()
    return kernel


class ControlledX(DoubleGate):
    r"""Controlled-X gate.

    **Operator Representation:**

    .. math::

        CX(s) = e^{-i \frac{s}{\hbar} \hat{x}_1 \hat{p}_2}

    **Symplectic Transformation:**

    .. math::

        CX^\dagger(s)
        \begin{pmatrix}
            \hat{a}_1 \\
            \hat{a}_2 \\
            \hat{a}_1^\dagger \\
            \hat{a}_2^\dagger \\
        \end{pmatrix}
        CX(s) =
        \begin{pmatrix}
            1           & -\frac{s}{2} & 0           & \frac{s}{2}  \\
            \frac{s}{2} & 1            & \frac{s}{2} & 0            \\
            0           & \frac{s}{2}  & 1           & -\frac{s}{2} \\
            \frac{s}{2} & 0            & \frac{s}{2} & 1            \\
        \end{pmatrix}
        \begin{pmatrix}
            \hat{a}_1 \\
            \hat{a}_2 \\
            \hat{a}_1^\dagger \\
            \hat{a}_2^\dagger \\
        \end{pmatrix}

    .. math::

        CX^\dagger(s)
        \begin{pmatrix}
            \hat{x}_1 \\
            \hat{x}_2 \\
            \hat{p}_1 \\
            \hat{p}_2 \\
        \end{pmatrix}
        CX(s) =
        \begin{pmatrix}
            1 & 0 & 0 & 0  \\
            s & 1 & 0 & 0  \\
            0 & 0 & 1 & -s \\
            0 & 0 & 0 & 1  \\
        \end{pmatrix}
        \begin{pmatrix}
            \hat{x}_1 \\
            \hat{x}_2 \\
            \hat{p}_1 \\
            \hat{p}_2 \\
        \end{pmatrix}

    **Decomposition Representation:**

    .. math::

        CX(s) = BS(\frac{\pi}{2} + \theta, 0) \left(S(r, 0) \otimes S(-r, 0)\right) BS(\theta, 0)

    where :math:`\sin(2 \theta) = -\frac{1}{\cosh r}, \quad
    \cos(2 \theta) = -\tanh r, \quad
    \sinh(r) = -\frac{s}{2}`.

    Args:
        inputs: The parameter of the gate. Default: ``None``
        nmode: The number of modes that the quantum operation acts on. Default: 2
        wires: The indices of the modes that the quantum operation acts on. Default: ``None``
        cutoff: The Fock space truncation. Default: ``None``
        den_mat: Whether to use density matrix representation. Default: ``False``
        requires_grad: Whether the parameters are ``nn.Parameter`` or ``buffer``.
            Default: ``False`` (which means ``buffer``)
    """

    def __init__(
        self,
        inputs: Any = None,
        nmode: int = 2,
        wires: int | list[int] | None = None,
        cutoff: int | None = None,
        den_mat: bool = False,
        requires_grad: bool = False,
    ) -> None:
        super().__init__(
            name='ControlledX',
            inputs=inputs,
            nmode=nmode,
            wires=wires,
            cutoff=cutoff,
            den_mat=den_mat,
            requires_grad=requires_grad,
        )
        self.npara = 1

    def inputs_to_tensor(self, inputs: Any = None) -> torch.Tensor:
        """Convert inputs to torch.Tensor."""
        while isinstance(inputs, list):
            inputs = inputs[0]
        if inputs is None:
            inputs = torch.rand(1)[0]
        return _as_real_tensor(inputs)

    def get_matrix(self, s: Any) -> torch.Tensor:
        """Get the local symplectic matrix acting on annihilation and creation operators."""
        # correspond to: U^+ (a a^+) U = s @ (a a^+)
        s = self.inputs_to_tensor(s).reshape(-1)
        one = s.new_ones(1)
        zero = s.new_zeros(1)
        x = s / 2
        mat = torch.stack([one, -x, zero, x, x, one, x, zero, zero, x, one, -x, x, zero, x, one]).reshape(4, 4) + 0j
        return mat

    def update_matrix(self) -> torch.Tensor:
        """Update the local symplectic matrix acting on annihilation and creation operators."""
        matrix = self.get_matrix(self.s)
        self.matrix = matrix.detach()
        return matrix

    def get_matrix_state(self, s: Any) -> torch.Tensor:
        """Get the local transformation matrix acting on Fock state tensors."""
        s = self.inputs_to_tensor(s).reshape(-1)
        zero = s.new_zeros(1)
        r = torch.arcsinh(-s / 2)
        theta = torch.atan2(-1 / torch.cosh(r), -torch.tanh(r)) / 2
        mat_bs1 = BeamSplitter([theta, zero], cutoff=self.cutoff).update_matrix_state()
        mat_s1 = Squeezing([r, zero], cutoff=self.cutoff).update_matrix_state()
        mat_s2 = Squeezing([-r, zero], cutoff=self.cutoff).update_matrix_state()
        mat_bs2 = BeamSplitter([theta + torch.pi / 2, zero], cutoff=self.cutoff).update_matrix_state()
        mat = torch.einsum('abcd,ce,df,efgh->abgh', mat_bs2, mat_s1, mat_s2, mat_bs1)
        return mat

    def update_matrix_state(self) -> torch.Tensor:
        """Update the local transformation matrix acting on Fock state tensors."""
        return self.get_matrix_state(self.s)

    def get_transform_xp(self, s: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """Get the local affine symplectic transformation acting on quadrature operators in ``xxpp`` order."""
        s = self.inputs_to_tensor(s).reshape(-1)
        one = s.new_ones(1)
        zero = s.new_zeros(1)
        mat1 = torch.stack([one, zero, s, one]).reshape(2, 2)
        mat2 = torch.stack([one, -s, zero, one]).reshape(2, 2)
        matrix_xp = torch.block_diag(mat1, mat2)
        vector_xp = s.new_zeros(4, 1)
        return matrix_xp, vector_xp

    def update_transform_xp(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Update the local affine symplectic transformation acting on quadrature operators in ``xxpp`` order."""
        matrix_xp, vector_xp = self.get_transform_xp(self.s)
        self.matrix_xp = matrix_xp.detach()
        self.vector_xp = vector_xp.detach()
        return matrix_xp, vector_xp

    def get_bargmann(self) -> BargmannPolyExp:
        """Return the controlled-X kernel, with output variables before input variables."""
        return _controlled_bargmann(self.s, controlled_z=False)

    def init_para(self, inputs: Any = None) -> None:
        """Initialize the parameters."""
        s = self.inputs_to_tensor(inputs)
        if self.requires_grad:
            self.s = nn.Parameter(s)
        else:
            self.register_buffer('s', s)
        self.update_matrix()
        self.update_transform_xp()

    def extra_repr(self) -> str:
        return f'wires={self.wires}, s={self.s.item()}'


class ControlledZ(DoubleGate):
    r"""Controlled-Z gate.

    **Operator Representation:**

    .. math::

        CZ(s) = e^{-i \frac{s}{\hbar} \hat{x}_1 \hat{x}_2}

    **Symplectic Transformation:**

    .. math::

        CZ^\dagger(s)
        \begin{pmatrix}
            \hat{a}_1 \\
            \hat{a}_2 \\
            \hat{a}_1^\dagger \\
            \hat{a}_2^\dagger \\
        \end{pmatrix}
        CZ(s) =
        \begin{pmatrix}
            1              & i \frac{s}{2}  & 0              & i \frac{s}{2}  \\
            i \frac{s}{2}  & 1              & i \frac{s}{2}  & 0              \\
            0              & -i \frac{s}{2} & 1              & -i \frac{s}{2} \\
            -i \frac{s}{2} & 0              & -i \frac{s}{2} & 1              \\
        \end{pmatrix}
        \begin{pmatrix}
            \hat{a}_1 \\
            \hat{a}_2 \\
            \hat{a}_1^\dagger \\
            \hat{a}_2^\dagger \\
        \end{pmatrix}

    .. math::

        CZ^\dagger(s)
        \begin{pmatrix}
            \hat{x}_1 \\
            \hat{x}_2 \\
            \hat{p}_1 \\
            \hat{p}_2 \\
        \end{pmatrix}
        CZ(s) =
        \begin{pmatrix}
            1 & 0 & 0 & 0 \\
            0 & 1 & 0 & 0 \\
            0 & s & 1 & 0 \\
            s & 0 & 0 & 1 \\
        \end{pmatrix}
        \begin{pmatrix}
            \hat{x}_1 \\
            \hat{x}_2 \\
            \hat{p}_1 \\
            \hat{p}_2 \\
        \end{pmatrix}

    **Decomposition Representation:**

    .. math::

        CZ(s) = PS_2(\pi/2) CX(s) PS_2^\dagger(\pi/2)

    Args:
        inputs: The parameter of the gate. Default: ``None``
        nmode: The number of modes that the quantum operation acts on. Default: 2
        wires: The indices of the modes that the quantum operation acts on. Default: ``None``
        cutoff: The Fock space truncation. Default: ``None``
        den_mat: Whether to use density matrix representation. Default: ``False``
        requires_grad: Whether the parameters are ``nn.Parameter`` or ``buffer``.
            Default: ``False`` (which means ``buffer``)
    """

    def __init__(
        self,
        inputs: Any = None,
        nmode: int = 2,
        wires: int | list[int] | None = None,
        cutoff: int | None = None,
        den_mat: bool = False,
        requires_grad: bool = False,
    ) -> None:
        super().__init__(
            name='ControlledZ',
            inputs=inputs,
            nmode=nmode,
            wires=wires,
            cutoff=cutoff,
            den_mat=den_mat,
            requires_grad=requires_grad,
        )
        self.npara = 1

    def inputs_to_tensor(self, inputs: Any = None) -> torch.Tensor:
        """Convert inputs to torch.Tensor."""
        while isinstance(inputs, list):
            inputs = inputs[0]
        if inputs is None:
            inputs = torch.rand(1)[0]
        return _as_real_tensor(inputs)

    def get_matrix(self, s: Any) -> torch.Tensor:
        """Get the local symplectic matrix acting on annihilation and creation operators."""
        # correspond to: U^+ (a a^+) U = s @ (a a^+)
        s = self.inputs_to_tensor(s).reshape(-1)
        one = s.new_ones(1) + 0j
        zero = s.new_zeros(1) + 0j
        x = 1j * s / 2
        mat = torch.stack([one, x, zero, x, x, one, x, zero, zero, -x, one, -x, -x, zero, -x, one]).reshape(4, 4)
        return mat

    def update_matrix(self) -> torch.Tensor:
        """Update the local symplectic matrix acting on annihilation and creation operators."""
        matrix = self.get_matrix(self.s)
        self.matrix = matrix.detach()
        return matrix

    def get_matrix_state(self, s: Any) -> torch.Tensor:
        """Get the local transformation matrix acting on Fock state tensors."""
        s = self.inputs_to_tensor(s)
        theta = torch.tensor(torch.pi / 2, dtype=s.dtype, device=s.device)
        mat_ps1 = PhaseShift(-theta, cutoff=self.cutoff).update_matrix_state()
        mat_cx = ControlledX(s, cutoff=self.cutoff).update_matrix_state()
        mat_ps2 = PhaseShift(theta, cutoff=self.cutoff).update_matrix_state()
        mat = torch.einsum('an,mnkl,lb->makb', mat_ps2, mat_cx, mat_ps1)
        return mat

    def update_matrix_state(self) -> torch.Tensor:
        """Update the local transformation matrix acting on Fock state tensors."""
        return self.get_matrix_state(self.s)

    def get_transform_xp(self, s: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """Get the local affine symplectic transformation acting on quadrature operators in ``xxpp`` order."""
        s = self.inputs_to_tensor(s).reshape(-1)
        zero = s.new_zeros(1)
        mat1 = torch.eye(4, dtype=s.dtype, device=s.device)
        mat2 = torch.stack([zero, zero, s, s]).reshape(-1).diag_embed().fliplr().reshape(4, 4)
        matrix_xp = mat1 + mat2
        vector_xp = s.new_zeros(4, 1)
        return matrix_xp, vector_xp

    def update_transform_xp(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Update the local affine symplectic transformation acting on quadrature operators in ``xxpp`` order."""
        matrix_xp, vector_xp = self.get_transform_xp(self.s)
        self.matrix_xp = matrix_xp.detach()
        self.vector_xp = vector_xp.detach()
        return matrix_xp, vector_xp

    def get_bargmann(self) -> BargmannPolyExp:
        """Return the controlled-Z kernel, with output variables before input variables."""
        return _controlled_bargmann(self.s, controlled_z=True)

    def init_para(self, inputs: Any = None) -> None:
        """Initialize the parameters."""
        s = self.inputs_to_tensor(inputs)
        if self.requires_grad:
            self.s = nn.Parameter(s)
        else:
            self.register_buffer('s', s)
        self.update_matrix()
        self.update_transform_xp()

    def extra_repr(self) -> str:
        return f'wires={self.wires}, s={self.s.item()}'


class CubicPhase(SingleGate):
    r"""Cubic phase gate.

    **Operator Representation:**

    .. math::

        CP(\gamma) = e^{i \frac{\gamma}{3 \hbar} \hat{x}^3}

    **Operator Transformation:**

    .. math::

        CP^\dagger(\gamma) \hat{a} CP(\gamma) = \hat{a} + i\frac{\gamma(\hat{a} + \hat{a}^\dagger)^2}{2\sqrt{2/\hbar}}

    .. math::

        CP^\dagger(\gamma) \hat{x} CP(\gamma) &= \hat{x}, \\
        CP^\dagger(\gamma) \hat{p} CP(\gamma) &= \hat{p} + \gamma\hat{x}^2.

    Args:
        inputs: The parameter of the gate. Default: ``None``
        nmode: The number of modes that the quantum operation acts on. Default: 1
        wires: The indices of the modes that the quantum operation acts on. Default: ``None``
        cutoff: The Fock space truncation. Default: ``None``
        den_mat: Whether to use density matrix representation. Default: ``False``
        requires_grad: Whether the parameters are ``nn.Parameter`` or ``buffer``.
            Default: ``False`` (which means ``buffer``)
    """

    def __init__(
        self,
        inputs: Any = None,
        nmode: int = 1,
        wires: int | list[int] | None = None,
        cutoff: int | None = None,
        den_mat: bool = False,
        requires_grad: bool = False,
    ) -> None:
        super().__init__(
            name='CubicPhase',
            inputs=inputs,
            nmode=nmode,
            wires=wires,
            cutoff=cutoff,
            den_mat=den_mat,
            requires_grad=requires_grad,
        )
        self.npara = 1

    def inputs_to_tensor(self, inputs: Any = None) -> torch.Tensor:
        """Convert inputs to torch.Tensor."""
        while isinstance(inputs, list):
            inputs = inputs[0]
        if inputs is None:
            inputs = torch.rand(1)[0]
        return _as_real_tensor(inputs)

    def get_matrix_state(self, gamma: Any) -> torch.Tensor:
        """Get the local transformation matrix acting on Fock state tensors."""
        gamma = self.inputs_to_tensor(gamma)
        a, ad = ladder_ops(self.cutoff, gamma.dtype, device=gamma.device)
        x = (a + ad) * dqp.hbar**0.5 / (2 * dqp.kappa)
        mat = torch.matrix_exp(1j * gamma * torch.matrix_power(x, 3) / (3 * dqp.hbar)).reshape([self.cutoff] * 2)
        return mat

    def update_matrix_state(self) -> torch.Tensor:
        """Update the local transformation matrix acting on Fock state tensors."""
        return self.get_matrix_state(self.gamma)

    def init_para(self, inputs: Any = None) -> None:
        """Initialize the parameters."""
        gamma = self.inputs_to_tensor(inputs)
        if self.requires_grad:
            self.gamma = nn.Parameter(gamma)
        else:
            self.register_buffer('gamma', gamma)

    def extra_repr(self) -> str:
        return f'wires={self.wires}, gamma={self.gamma.item()}'


class Kerr(SingleGate):
    r"""Kerr gate.

    **Operator Representation:**

    .. math::

        K(\kappa) = e^{i \kappa \hat{n}^2}

    **Operator Transformation:**

    .. math::

        K^\dagger(\kappa) \hat{a} K(\kappa) &= e^{i \kappa (2 \hat{a}^\dagger \hat{a} + 1)} \hat{a}
                                             = \hat{a} e^{i \kappa (2 \hat{a}^\dagger \hat{a} - 1)}, \\
        K^\dagger(\kappa) \hat{a}^\dagger K(\kappa) &= \hat{a}^\dagger e^{-i \kappa (2 \hat{a}^\dagger \hat{a} + 1)}
                                                     = e^{i \kappa (2 \hat{a}^\dagger \hat{a} + 1)} \hat{a}^\dagger.

    Args:
        inputs: The parameter of the gate. Default: ``None``
        nmode: The number of modes that the quantum operation acts on. Default: 1
        wires: The indices of the modes that the quantum operation acts on. Default: ``None``
        cutoff: The Fock space truncation. Default: ``None``
        den_mat: Whether to use density matrix representation. Default: ``False``
        requires_grad: Whether the parameters are ``nn.Parameter`` or ``buffer``.
            Default: ``False`` (which means ``buffer``)
    """

    def __init__(
        self,
        inputs: Any = None,
        nmode: int = 1,
        wires: int | list[int] | None = None,
        cutoff: int | None = None,
        den_mat: bool = False,
        requires_grad: bool = False,
    ) -> None:
        super().__init__(
            name='Kerr',
            inputs=inputs,
            nmode=nmode,
            wires=wires,
            cutoff=cutoff,
            den_mat=den_mat,
            requires_grad=requires_grad,
        )
        self.npara = 1

    def inputs_to_tensor(self, inputs: Any = None) -> torch.Tensor:
        """Convert inputs to torch.Tensor."""
        while isinstance(inputs, list):
            inputs = inputs[0]
        if inputs is None:
            inputs = torch.rand(1)[0]
        return _as_real_tensor(inputs)

    def get_matrix_state(self, kappa: Any) -> torch.Tensor:
        """Get the local transformation matrix acting on Fock state tensors."""
        kappa = self.inputs_to_tensor(kappa)
        n = torch.arange(self.cutoff, dtype=kappa.dtype, device=kappa.device)
        mat = torch.exp(1j * kappa * n**2).diag_embed().reshape([self.cutoff] * 2)
        return mat

    def update_matrix_state(self) -> torch.Tensor:
        """Update the local transformation matrix acting on Fock state tensors."""
        return self.get_matrix_state(self.kappa)

    def init_para(self, inputs: Any = None) -> None:
        """Initialize the parameters."""
        kappa = self.inputs_to_tensor(inputs)
        if self.requires_grad:
            self.kappa = nn.Parameter(kappa)
        else:
            self.register_buffer('kappa', kappa)

    def extra_repr(self) -> str:
        return f'wires={self.wires}, kappa={self.kappa.item()}'


class CrossKerr(DoubleGate):
    r"""Cross-Kerr gate.

    **Operator Representation:**

    .. math::

        CK(\kappa) = e^{i \kappa \hat{n}_1 \hat{n}_2}

    **Operator Transformation:**

    .. math::

        CK^\dagger(\kappa) \hat{a}_1 CK(\kappa) &= e^{i \kappa \hat{n}_2} \hat{a}_1
                                                 = \hat{a}_1 e^{i \kappa \hat{n}_2}, \\
        CK^\dagger(\kappa) \hat{a}_2 CK(\kappa) &= e^{i \kappa \hat{n}_1} \hat{a}_2
                                                 = \hat{a}_2 e^{i \kappa \hat{n}_1}, \\
        CK^\dagger(\kappa) \hat{a}_1^\dagger CK(\kappa) &= e^{-i \kappa \hat{n}_2} \hat{a}_1^\dagger
                                                         = \hat{a}_1^\dagger e^{-i \kappa \hat{n}_2}, \\
        CK^\dagger(\kappa) \hat{a}_2^\dagger CK(\kappa) &= e^{-i \kappa \hat{n}_1} \hat{a}_2^\dagger
                                                         = \hat{a}_2^\dagger e^{-i \kappa \hat{n}_1}.

    Args:
        inputs: The parameter of the gate. Default: ``None``
        nmode: The number of modes that the quantum operation acts on. Default: 2
        wires: The indices of the modes that the quantum operation acts on. Default: ``None``
        cutoff: The Fock space truncation. Default: ``None``
        den_mat: Whether to use density matrix representation. Default: ``False``
        requires_grad: Whether the parameters are ``nn.Parameter`` or ``buffer``.
            Default: ``False`` (which means ``buffer``)
    """

    def __init__(
        self,
        inputs: Any = None,
        nmode: int = 2,
        wires: int | list[int] | None = None,
        cutoff: int | None = None,
        den_mat: bool = False,
        requires_grad: bool = False,
    ) -> None:
        super().__init__(
            name='CrossKerr',
            inputs=inputs,
            nmode=nmode,
            wires=wires,
            cutoff=cutoff,
            den_mat=den_mat,
            requires_grad=requires_grad,
        )
        self.npara = 1

    def inputs_to_tensor(self, inputs: Any = None) -> torch.Tensor:
        """Convert inputs to torch.Tensor."""
        while isinstance(inputs, list):
            inputs = inputs[0]
        if inputs is None:
            inputs = torch.rand(1)[0]
        return _as_real_tensor(inputs)

    def get_matrix_state(self, kappa: Any) -> torch.Tensor:
        """Get the local transformation matrix acting on Fock state tensors."""
        kappa = self.inputs_to_tensor(kappa)
        n = torch.arange(self.cutoff, dtype=kappa.dtype, device=kappa.device)
        n1n2 = torch.kron(n, n)
        mat = torch.exp(1j * kappa * n1n2).diag_embed().reshape([self.cutoff] * 4)
        return mat

    def update_matrix_state(self) -> torch.Tensor:
        """Update the local transformation matrix acting on Fock state tensors."""
        return self.get_matrix_state(self.kappa)

    def init_para(self, inputs: Any = None) -> None:
        """Initialize the parameters."""
        kappa = self.inputs_to_tensor(inputs)
        if self.requires_grad:
            self.kappa = nn.Parameter(kappa)
        else:
            self.register_buffer('kappa', kappa)

    def extra_repr(self) -> str:
        return f'wires={self.wires}, kappa={self.kappa.item()}'


class DelayBS(Delay):
    r"""Delay loop with ``BeamSplitterTheta`` and ``PhaseShift``.

    Args:
        inputs: The parameters of the gate. Default: ``None``
        ntau: The delay in time bins, equal to the number of modes held in the loop. Default: 1
        nmode: The number of spatial modes that the quantum operation acts on. Default: 1
        wires: The indices of the modes that the quantum operation acts on. Default: ``None``
        cutoff: The Fock space truncation. Default: ``None``
        den_mat: Whether to use density matrix representation. Default: ``False``
        requires_grad: Whether the parameters are ``nn.Parameter`` or ``buffer``.
            Default: ``False`` (which means ``buffer``)
        loop_gates: The list of gates added to the delay loop. Default: ``None``
    """

    def __init__(
        self,
        inputs: Any = None,
        ntau: int = 1,
        nmode: int = 1,
        wires: int | list[int] | None = None,
        cutoff: int | None = None,
        den_mat: bool = False,
        requires_grad: bool = False,
        loop_gates: list | None = None,
    ) -> None:
        super().__init__(name='DelayBS', ntau=ntau, nmode=nmode, wires=wires, cutoff=cutoff, den_mat=den_mat)
        self.requires_grad = requires_grad
        bs = BeamSplitterTheta(
            inputs=None, nmode=2, wires=None, cutoff=cutoff, den_mat=den_mat, requires_grad=requires_grad
        )
        ps = PhaseShift(inputs=None, nmode=1, wires=None, cutoff=cutoff, den_mat=den_mat, requires_grad=requires_grad)
        self.gates.append(bs)
        self.gates.append(ps)
        self.npara = 2
        self.init_para(inputs)
        if loop_gates is not None:
            for gate in loop_gates:
                self.gates.append(gate)
                self.npara += gate.npara

    @property
    def theta(self) -> torch.Tensor:
        return self.gates[0].theta

    @property
    def phi(self) -> torch.Tensor:
        return self.gates[1].theta

    def extra_repr(self) -> str:
        return f'wires={self.wires}, ntau={self.ntau}, theta={self.theta.item()}, phi={self.phi.item()}'


class DelayMZI(Delay):
    r"""Delay loop with MZI.

    Args:
        inputs: The parameters of the gate. Default: ``None``
        ntau: The delay in time bins, equal to the number of modes held in the loop. Default: 1
        nmode: The number of spatial modes that the quantum operation acts on. Default: 1
        wires: The indices of the modes that the quantum operation acts on. Default: ``None``
        cutoff: The Fock space truncation. Default: ``None``
        den_mat: Whether to use density matrix representation. Default: ``False``
        requires_grad: Whether the parameters are ``nn.Parameter`` or ``buffer``.
            Default: ``False`` (which means ``buffer``)
        loop_gates: The list of gates added to the delay loop. Default: ``None``
    """

    def __init__(
        self,
        inputs: Any = None,
        ntau: int = 1,
        nmode: int = 1,
        wires: int | list[int] | None = None,
        cutoff: int | None = None,
        den_mat: bool = False,
        requires_grad: bool = False,
        loop_gates: list | None = None,
    ) -> None:
        super().__init__(name='DelayMZI', ntau=ntau, nmode=nmode, wires=wires, cutoff=cutoff, den_mat=den_mat)
        self.requires_grad = requires_grad
        mzi = MZI(
            inputs=inputs,
            nmode=2,
            wires=None,
            cutoff=cutoff,
            den_mat=den_mat,
            phi_first=False,
            requires_grad=requires_grad,
        )
        self.gates.append(mzi)
        self.npara = 2
        if loop_gates is not None:
            for gate in loop_gates:
                self.gates.append(gate)
                self.npara += gate.npara

    @property
    def theta(self) -> torch.Tensor:
        return self.gates[0].theta

    @property
    def phi(self) -> torch.Tensor:
        return self.gates[0].phi

    def extra_repr(self) -> str:
        return f'wires={self.wires}, ntau={self.ntau}, theta={self.theta.item()}, phi={self.phi.item()}'


class Barrier(Gate):
    """Barrier.

    Args:
        nmode: The number of modes that the quantum operation acts on. Default: 1
        wires: The indices of the modes that the quantum operation acts on. Default: ``None``
        cutoff: The Fock space truncation. Default: ``None``
    """

    def __init__(self, nmode: int = 1, wires: int | list[int] | None = None, cutoff: int | None = None) -> None:
        if wires is None:
            wires = list(range(nmode))
        super().__init__(name='Barrier', nmode=nmode, wires=wires, cutoff=cutoff)
        self.register_buffer('_one', torch.ones(()), persistent=False)

    def update_matrix_state(self) -> torch.Tensor:
        """Update the local transformation matrix acting on Fock state tensors."""
        nwire = len(self.wires)
        diagonal = (self._one + 0j).expand(self.cutoff**nwire)
        return diagonal.diag().reshape((self.cutoff,) * (2 * nwire))

    def get_bargmann(self) -> None:
        """Return ``None`` because a barrier does not change the state."""
        return None

    def forward(self, x: Any) -> Any:
        """Perform a forward pass."""
        return x

    def extra_repr(self) -> str:
        return f'wires={self.wires}'
