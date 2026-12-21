"""Numerically scaled contractions and structural checks for QEC readouts."""

import torch

from ..bargmann import BargmannPolyExp


def _can_specialize(value: torch.Tensor) -> bool:
    """Allow value-dependent shortcuts only without derivatives or implicit batch levels."""
    # A vmap level forbids scalar reads, and forward AD can carry a nonzero
    # tangent even when the primal is zero and requires_grad is false.
    if value.requires_grad or torch.autograd.forward_ad.unpack_dual(value).tangent is not None:
        return False
    # jvp also wraps constant labels. They have no tangent and their known
    # zeros still define the spacing of a logical-zero Bell input.
    functorch = torch._C._functorch
    while functorch.is_functorch_wrapped_tensor(value):
        if functorch.is_batchedtensor(value):
            return False
        value = functorch.get_unwrapped(value)
    return True


def _is_fock_lift(poly: BargmannPolyExp, cutoffs: tuple[int, ...]) -> bool:
    """Check for the unmodified Fock embedding without discarding derivatives."""
    if not poly.nfree or poly.aux_shape != cutoffs or not (_can_specialize(poly.mat_a) and _can_specialize(poly.vec_b)):
        return False
    exchange = torch.eye(poly.nvar, dtype=poly.dtype, device=poly.device).roll(poly.nfree, dims=0)
    return torch.equal(poly.mat_a, exchange.expand_as(poly.mat_a)) and not poly.vec_b.count_nonzero()


def _gaussian_contract_terms(
    mat_a: torch.Tensor, vec_b: torch.Tensor, pairs: list[tuple[int, int]], log_scale: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, list[int]]:
    """Keep the determinant prefactor and exponent separate for scaled polynomial evaluation."""
    nvar = mat_a.shape[-1]
    first = [int(i) for i, _ in pairs]
    second = [int(j) for _, j in pairs]
    integrated = first + second
    if len(set(integrated)) != len(integrated) or any(i < 0 or i >= nvar for i in integrated):
        raise ValueError('Integrated variable pairs must use distinct valid indices')
    remaining = list(range(nvar))
    factor = mat_a.new_ones(mat_a.shape[0])
    exponent = log_scale
    omega = torch.tensor([[0, 1], [1, 0]], dtype=mat_a.dtype, device=mat_a.device)
    transformed = torch._C._are_functorch_transforms_active()
    for first, second in pairs:
        pair_idx = [remaining.index(first), remaining.index(second)]
        keep_positions = [k for k in range(len(remaining)) if k not in pair_idx]
        idx = torch.tensor(pair_idx, dtype=torch.long, device=mat_a.device)
        keep_idx = torch.tensor(keep_positions, dtype=torch.long, device=mat_a.device)
        mat_a_ii = mat_a[:, idx][:, :, idx]
        mat_a_oi = mat_a[:, keep_idx][:, :, idx]
        mat_a_oo = mat_a[:, keep_idx][:, :, keep_idx]
        vec_b_i = vec_b[:, idx]
        vec_b_o = vec_b[:, keep_idx]
        rhs = torch.cat([mat_a_oi.mT, vec_b_i.unsqueeze(-1)], dim=-1)
        lhs = omega - mat_a_ii
        try:
            # Nested vmap(jacfwd) can return invalid LU solve tangents on CPU.
            # These systems are always 2x2. Keep the direct solve for ordinary calls.
            sol = torch.linalg.inv(lhs) @ rhs if transformed else torch.linalg.solve(lhs, rhs)
        except RuntimeError as exc:
            if 'singular' not in str(exc).lower():
                raise
            raise ValueError('Singular Gaussian integral; the kernel is not integrable over these variables') from exc
        mat_a = mat_a_oo + mat_a_oi @ sol[..., :-1]
        mat_a = (mat_a + mat_a.mT) / 2
        vec_b = vec_b_o + (mat_a_oi @ sol[..., -1:]).squeeze(-1)
        # det(I - omega A) = -det(omega - A). Avoid a second LU factorization
        # and its batched forward-AD path.
        det = lhs[:, 0, 1] * lhs[:, 1, 0] - lhs[:, 0, 0] * lhs[:, 1, 1]
        # Individual exponentials can overflow and underflow even when their product is finite.
        # Keep each determinant on its own square-root branch.
        term = (vec_b_i * sol[..., -1]).sum(-1) / 2
        exponent = term if exponent is None else exponent + term
        factor = factor / torch.sqrt(det)
        remaining = [remaining[k] for k in keep_positions]
    return mat_a, vec_b, factor, exponent, remaining


def _weighted_exp(
    coeff: torch.Tensor, exponent: torch.Tensor, factor: torch.Tensor, ket_coeff: torch.Tensor | None = None
) -> torch.Tensor:
    """Combine the exponential with its small coefficient before forming large powers."""
    if ket_coeff is None:
        half = (exponent / 2).exp()
        return coeff * half * factor * half
    # The outer product alone can underflow for coherent states with |alpha| > 27.
    # Contract the ket and bra separately, using the tensor_product superposition order.
    quarter = (exponent.reshape(*ket_coeff.shape, -1) / 4).exp()
    left = ket_coeff[..., None] * quarter * quarter
    right = ket_coeff.conj()[:, None] * quarter * quarter
    return (left * right).reshape_as(coeff) * factor


def scaled_contract(
    poly: BargmannPolyExp,
    pairs: list[tuple[int, int]],
    log_scale: torch.Tensor | None = None,
    ket_coeff: torch.Tensor | None = None,
) -> BargmannPolyExp:
    """Integrate a QEC kernel with an additive displacement exponent before exponentiating."""
    if any(i >= poly.nfree or j >= poly.nfree for i, j in pairs):
        raise ValueError('Only free variables can be integrated')
    batch, terms = poly.batch_size, poly.nlin
    a, b, factor, exponent, _ = _gaussian_contract_terms(
        poly.mat_a.flatten(0, 1), poly.vec_b.flatten(0, 1), pairs, log_scale
    )
    shape = (batch, terms) + (1,) * poly.naux
    factor = factor.reshape(shape)
    coeff = (
        poly.coeff_c * factor
        if exponent is None
        else _weighted_exp(poly.coeff_c, exponent.expand(batch * terms).reshape(shape), factor, ket_coeff)
    )
    return BargmannPolyExp._from_tensors(
        a.reshape(batch, terms, a.shape[-1], a.shape[-1]),
        b.reshape(batch, terms, b.shape[-1]),
        coeff,
    )
