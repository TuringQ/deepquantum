"""Photon-count records paired with their native conditional states."""

import math

import pytest
import torch

import deepquantum as dq
import deepquantum.photonic as dqp
from deepquantum.photonic import bargmann


@pytest.mark.parametrize('backend', ['fock', 'bargmann'])
def test_unresolved_herald_records_and_weighted_inputs(backend):
    # Half a pair, half vacuum. After 50:50 taps the four probabilities are 5/8, 1/8, 1/8, 1/8.
    rho = torch.zeros(2, 16, 16, dtype=torch.cdouble)
    rho[0, 0, 0], rho[0, 3, 3], rho[1, 0, 0] = 0.2, 0.2, 0.7
    source = dq.FockState(rho.reshape(2, *([2] * 8)), basis=False, den_mat=True)
    cir = dq.QumodeCircuit(4, source, cutoff=2, backend=backend, basis=False, den_mat=True)
    cir.bs([2, 0], [math.pi / 4, 0.0])
    cir.bs([3, 1], [math.pi / 4, 0.0])
    cir.double()
    cir()
    torch.manual_seed(18)
    rec, retained, p = cir.measure(shots=32, wires=[1, 0], detector='threshold', with_state=True, with_prob=True)
    assert rec.shape == (2, 32, 2) and rec.dtype == torch.long and p.shape == (2, 32)
    assert not rec[1].any()
    assert len(rec[0].unique(dim=0)) == 4
    dm = retained.to_fock(2) if backend == 'bargmann' else retained.state
    for event in rec.flatten(0, 1).unique(dim=0):
        b, s = (rec == event).all(-1).nonzero(as_tuple=True)
        target, weight = cir.post_select([1, 0], event.tolist(), detector='threshold', normalize=False)
        target = target.to_fock(2) if backend == 'bargmann' else target.state
        torch.testing.assert_close(dm[b * 32 + s], target[b] / weight[b, None, None, None, None])
        prob = torch.where(b == 1, 1.0, 0.125 if event.any() else 0.625).to(p)
        torch.testing.assert_close(p[b, s], prob, atol=2e-7, rtol=0)
    if backend == 'bargmann':
        torch.manual_seed(18)
        shots = 8192
        counts = cir.measure(shots, wires=[0, 1], detector='threshold', with_prob=True)
        for event, (count, probability) in counts[0].items():
            target = 0.125 if event.state.any() else 0.625
            assert probability.item() == pytest.approx(target, abs=2e-7)
            assert abs(count - shots * target) < 5 * math.sqrt(shots * target * (1 - target))
        assert sum(v[0] for v in counts[0].values()) == shots
        assert counts[1][dq.FockState([0, 0])][0] == shots
    _, nothing, p_all = cir.measure(shots=3, detector='threshold', with_state=True, with_prob=True)
    assert nothing is None and p_all.shape == (2, 3)


@pytest.mark.parametrize('submodes', [False, True])
def test_sampled_threshold_memory_feeds_next_step(submodes):
    loop = dq.QumodeCircuit(1, 'vac', cutoff=2, backend='bargmann', den_mat=True, detector='threshold')
    loop.s(0, torch.tensor(0.55, dtype=torch.double), 0.0)
    loop.ps(0, encode=True)
    loop.delay(0, ntau=1, inputs=[0.65, 0.12])
    if submodes:
        loop.set_hardware_model(dqp.HardwareModel().s(0).submodes(relative_r=[1.0, 0.4]))
    loop.double()
    data = torch.tensor([[0.0], [0.32]], dtype=torch.double, requires_grad=True)
    loop(data)
    torch.manual_seed(9)
    shots = 12
    rec, mem, p = loop.measure(shots, with_state=True, with_prob=True)
    assert set(rec.flatten().tolist()) == {0, 1}
    torch.testing.assert_close(mem.norm(), torch.ones_like(p.flatten()))
    feedback = rec.reshape(-1, 1).to(data) * (math.pi / 2)
    loop(feedback, memory=mem)
    _, next_vac = loop.post_select(0, 0)
    full = loop.global_circuit(2)
    full(torch.cat((data.repeat_interleave(shots, dim=0), feedback), dim=-1))
    ports = loop.tdm_output_wires(2).flatten()
    joint = torch.stack([full.post_select(ports, [i, 0], normalize=False)[1] for i in (0, 1)])
    expected = joint[rec.flatten(), torch.arange(p.numel())]
    torch.testing.assert_close(next_vac * p.flatten(), expected, atol=1e-12, rtol=0)
    torch.testing.assert_close(
        torch.autograd.grad((next_vac * p.flatten()).sum(), data)[0],
        torch.autograd.grad(expected.sum(), data)[0],
        atol=2e-11,
        rtol=0,
    )
    if not submodes:
        shot = rec[0, :, 0].nonzero()[0, 0]
        phases = data.new_tensor([[0.0], [math.pi / 2]])
        loop(phases, memory=mem._select_batch(shot))
        _, alternative = loop.post_select(0, 0)
        full(torch.cat((torch.zeros_like(phases), phases), dim=1))
        torch.testing.assert_close(alternative * p[0, shot], full.post_select(ports, [1, 0], normalize=False)[1])
        torch.testing.assert_close(alternative, data.new_tensor([0.719704, 0.622951]), atol=1e-6, rtol=0)


def _sample_pnr_count(cir, u, with_state, monkeypatch):
    """Sample one photon count on wire 0 with the uniform random number fixed at ``u``."""
    with monkeypatch.context() as m:
        m.setattr(torch, 'rand', lambda size, **kw: torch.full(size, u, **kw))
        result = cir.measure(shots=1, wires=[0], detector='pnrd', with_state=with_state, with_prob=with_state)
    if not with_state:
        assert len(result) == 1
        ((event, shots),) = result.items()
        assert shots == 1
        return event.state.item()
    record, state, prob = result
    count = record.item()
    reference, weight = cir.post_select([0], [count])
    assert record.device == state.mat_a.device == prob.device == reference.mat_a.device
    assert prob.dtype == state.mat_a.real.dtype == reference.mat_a.real.dtype
    assert prob.item() == pytest.approx(weight.item(), rel=2e-4, abs=0)
    assert state.norm().item() == pytest.approx(1.0, abs=2e-5)
    cutoff = max(16, count + 1)
    torch.testing.assert_close(state.to_fock(cutoff), reference.to_fock(cutoff), atol=2e-5, rtol=2e-4)
    return count


@pytest.mark.parametrize('with_state', [False, True])
@pytest.mark.parametrize(('device', 'dtype'), [('cpu', torch.float64), ('cpu', torch.float32), ('mps', torch.float32)])
def test_pnr_tail_sampling(monkeypatch, device, dtype, with_state):
    """Check that a uniform random number close to 1 selects the correct photon count."""
    if device == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('MPS is unavailable')
    cir = dq.QumodeCircuit(2, 'vac', backend='bargmann')
    cir.s2([0, 1], r=torch.tensor(1.1, dtype=dtype), theta=torch.tensor(0.2, dtype=dtype))
    cir.d(0, r=torch.tensor(1.2, dtype=dtype), theta=torch.tensor(0.1, dtype=dtype))
    cir.to(dtype).to(device)
    state = cir()
    # Double-precision CDF at 46 and 47 is 0.999999877828 and 0.999999915962.
    assert _sample_pnr_count(cir, 1 - torch.finfo(torch.float32).eps, with_state, monkeypatch) == 47
    assert state.mat_a.device.type == device
    assert state.mat_a.real.dtype == dtype


@pytest.mark.parametrize('backend', ['gaussian', 'bargmann'])
def test_lossy_pnr_tail_preserves_input_roundoff(monkeypatch, backend):
    # The original single-precision density kernel can have a small imaginary trace after loss.
    for dtype in (torch.float32, torch.float64):
        cir = dq.QumodeCircuit(2, 'vac', backend=backend, den_mat=True)
        cir.s2([0, 1], r=0.6, theta=0.2)
        cir.d(0, r=0.75, theta=0.1)
        cir.bs([0, 1], [0.51, 0.6])
        cir.loss_t(0, 0.36)
        cir.to(dtype)
        cir()
        assert _sample_pnr_count(cir, 1 - torch.finfo(torch.float32).eps, True, monkeypatch) == 11


@pytest.mark.parametrize('with_state', [False, True])
def test_pnr_gap_is_not_a_tail_cutoff(monkeypatch, with_state):
    """Preserve a nonzero probability above several consecutive empty photon bins."""
    psi = torch.zeros(1, 9, 2, dtype=torch.cdouble)
    psi[0, 0, 0], psi[0, 8, 1] = math.sqrt(0.99), math.sqrt(0.01)
    cir = dq.QumodeCircuit(2, psi, backend='bargmann', cutoff=9)
    cir()
    assert _sample_pnr_count(cir, 0.995, with_state, monkeypatch) == 8


def test_total_photon_probabilities_match_full_density(monkeypatch):
    # A coherent superposition gives complex cross terms. Compare the unnormalized counts after loss.
    a = torch.zeros(1, 2, 2, 2, dtype=torch.cdouble)
    b = torch.tensor([[[0.3, 0.1j], [0.2j, -0.6]]], dtype=torch.cdouble)
    c = torch.tensor([[0.4j, 0.7]], dtype=torch.cdouble)
    initial = dq.BargmannState(bargmann.BargmannPolyExp(a, b, c)).to_dm()
    cir = dq.QumodeCircuit(2, initial, backend='bargmann', den_mat=True)
    cir.s2([0, 1], 0.37, 0.5)
    cir.bs([0, 1], [0.23, 0.75])
    cir.loss_t(0, 0.7)
    cir.double()
    state = cir()
    width = 5
    diagonal = state.to_fock(width).reshape(width**2, width**2).diagonal().real.reshape(width, width)
    expected = torch.stack([sum(diagonal[k, n - k] for k in range(n + 1)) for n in range(width)])
    # Force separate blocks for the four density terms.
    monkeypatch.setattr('deepquantum.photonic.bargmann._max_work_bytes', 5000)
    actual = bargmann._total_photon_probabilities(state.polyexp, width)
    torch.testing.assert_close(actual[0], expected, atol=1e-13, rtol=1e-12)


@pytest.mark.parametrize(('device', 'dtype'), [('cpu', torch.double), ('cpu', torch.float), ('mps', torch.float)])
def test_four_submode_pnr_tail(monkeypatch, device, dtype):
    if device == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('MPS is unavailable')
    cir = dq.QumodeCircuit(2, 'vac', backend='bargmann', den_mat=True, cutoff=2)
    cir.s2([0, 1], torch.tensor(0.7, dtype=dtype), 0.0)
    cir.set_hardware_model(dqp.HardwareModel().s2().submodes(relative_r=[1.0] * 4))
    cir.to(dtype).to(device)
    cir()
    # Four independent thermal modes give P(n) = C(n+3, 3) (1-q)^4 q^n.
    q = math.tanh(0.7) ** 2
    for u in (0.995, 1 - torch.finfo(torch.float32).eps):
        count = _sample_pnr_count(cir, u, False, monkeypatch)
        below = sum(math.comb(n + 3, 3) * (1 - q) ** 4 * q**n for n in range(count))
        assert below <= u < below + math.comb(count + 3, 3) * (1 - q) ** 4 * q**count


@pytest.mark.parametrize(('device', 'dtype'), [('cpu', torch.double), ('cpu', torch.float), ('mps', torch.float)])
def test_four_submode_pnr_conditional_state_and_next_count(monkeypatch, device, dtype):
    if device == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('MPS is unavailable')
    r = torch.tensor(0.7, dtype=dtype, device=device, requires_grad=True)
    cir = dq.QumodeCircuit(2, 'vac', backend='bargmann', den_mat=True, cutoff=2)
    cir.s2([0, 1], r, 0.0)
    cir.set_hardware_model(dqp.HardwareModel().s2().submodes(relative_r=[1.0] * 4))
    cir.to(dtype).to(device)
    cir()
    monkeypatch.setattr(torch, 'rand', lambda size, **kw: torch.full(size, 0.995, **kw))
    records, state, prob = cir.measure(1, wires=1, with_state=True, with_prob=True)
    assert records.item() == 9
    assert state.nmode == 4 and state.den_mat
    selected, weight = cir.post_select(1, 9)
    both, empty, joint = cir.measure(1, wires=[1, 0], with_state=True, with_prob=True)
    assert both.tolist() == [[[9, 9]]] and empty is None
    # All C(12, 3) occupations of the retained modes have equal weights and sum to nine.
    q = r.tanh().square()
    expected = math.comb(12, 3) * (1 - q) ** 4 * q**9
    diagonal = r.new_tensor([math.comb(11 - k, 2) / math.comb(12, 3) for k in range(10)])
    for branch in (selected, state):
        torch.testing.assert_close(branch.norm(), torch.ones_like(weight))
        rho = branch.partial_trace([1, 2, 3]).to_fock(10)[0]
        torch.testing.assert_close(rho, diagonal.diag().to(rho.dtype))
    for p in (prob, weight, joint):
        torch.testing.assert_close(p.squeeze(), expected)
        torch.testing.assert_close(
            torch.autograd.grad(p, r, retain_graph=True), torch.autograd.grad(expected, r, retain_graph=True)
        )


def test_spatial_pnr_conditional_matrix_and_evolution():
    # Interference and loss leave off-diagonal elements on the two unmeasured modes.
    r = torch.tensor(0.41, dtype=torch.double, requires_grad=True)
    cir = dq.QumodeCircuit(2, 'vac', backend='bargmann', den_mat=True, cutoff=3)
    cir.s2([0, 1], r, 0.31)
    cir.bs([0, 1], [0.21, 0.45])
    cir.d(0, 0.32, 0.27)
    cir.loss_t(1, 0.8)
    cir.set_hardware_model(dqp.HardwareModel().s2().submodes(relative_r=[1.0, 0.6]))
    cir.double()
    full = cir().to_joint().to_fock(3)
    state, _ = cir.post_select(1, 2, normalize=False)
    ref = sum(full[:, :, :, j, 2 - j, :, :, j, 2 - j] for j in range(3))
    torch.testing.assert_close(state.to_fock(3), ref)
    # Send the unnormalized posterior through an encoded phase shift and differentiate a coherence.
    phase = torch.tensor([[0.12], [0.74]], dtype=torch.double, requires_grad=True)
    follow = dq.QumodeCircuit(2, state, backend='bargmann', den_mat=True)
    follow.ps(0, encode=True)
    follow.double()
    actual = follow(phase).to_fock(3)
    n = torch.arange(3)
    rotation = torch.exp(1j * phase * n)
    expected = ref * rotation[:, :, None, None, None] * rotation[:, None, None, :, None].conj()
    torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-13)
    torch.testing.assert_close(
        torch.autograd.grad(actual.real.sum(), (r, phase), retain_graph=True),
        torch.autograd.grad(expected.real.sum(), (r, phase)),
    )


def test_spatial_pnr_vacuum_after_nonzero_count_and_joint_budget(monkeypatch):
    # The last port is vacuum. Its only bin must retain the probability of the first event.
    r = torch.tensor(0.55, dtype=torch.double, requires_grad=True)
    cir = dq.QumodeCircuit(3, 'vac', backend='bargmann', den_mat=True)
    cir.s2([0, 1], r, 0.0)
    cir.set_hardware_model(dqp.HardwareModel().s2().submodes(relative_r=[1.0, 1.0]))
    cir.double()
    cir()
    monkeypatch.setattr(torch, 'rand', lambda size, **kw: torch.full(size, 0.9, **kw))
    ((event, (_, probability)),) = cir.measure(1, wires=[1, 2], with_prob=True).items()
    assert event.state.tolist() == [2, 0]
    q = r.tanh().square()
    expected = 3 * (1 - q).square() * q.square()
    torch.testing.assert_close(probability, expected)
    torch.testing.assert_close(torch.autograd.grad(probability, r), torch.autograd.grad(expected, r))
    # The two one-port series fit separately. The joint triangular system does not.
    monkeypatch.setattr(bargmann, '_memory_limits', {})
    dqp.set_bargmann_memory_limit('cpu', 64 * 1024)
    cir.post_select(1, 9)
    with pytest.raises(MemoryError, match='single Bargmann recurrence.*65536 bytes'):
        cir.post_select([1, 2], [9, 9])


@pytest.mark.parametrize('backend', ['bargmann', 'gaussian'])
@pytest.mark.parametrize('lost_port', [0, 1])
def test_submode_pnr_conditional_loss_endpoint(monkeypatch, backend, lost_port):
    r = torch.tensor(0.55, dtype=torch.double)
    t = torch.tensor(0.0, dtype=torch.double, requires_grad=True)
    cir = dq.QumodeCircuit(2, 'vac', backend=backend, den_mat=True)
    cir.s2([0, 1], r, 0.0)
    model = dqp.HardwareModel().s2().submodes(relative_r=[1.0] * 3)
    cir.set_hardware_model(model.output(lost_port).loss(t=t))
    cir.double()
    cir()
    monkeypatch.setattr(torch, 'rand', lambda size, **kw: torch.full(size, 0.93, **kw))
    counts, sampled, prob = cir.measure(1, wires=1, with_state=True, with_prob=True)
    selected, weight = cir.post_select(1, counts.item())
    q = r.tanh().square()
    if lost_port == 0:
        # Conditioning on three photons leaves three partners that can each be lost.
        assert counts.item() == 3
        expected = 10 * (1 - q) ** 3 * q**3 + 0 * t
        vacuum = (1 - t) ** 3
    else:
        # Conditioning on no detection changes the weight of the vacuum through normalization.
        assert counts.item() == 0
        expected = (1 + t * r.sinh().square()) ** -3
        vacuum = (1 - q) ** 3 / expected
    for state, p in ((sampled, prob), (selected, weight)):
        for actual, ref in ((p.squeeze(), expected), (state.to_fock(1).real.squeeze(), vacuum)):
            torch.testing.assert_close(actual, ref)
            torch.testing.assert_close(
                torch.autograd.grad(actual, t, retain_graph=True), torch.autograd.grad(ref, t, retain_graph=True)
            )


def test_submode_pnr_terminal_weight_and_gradient(monkeypatch):
    # Four equally squeezed vacua contain k pairs with probability (k+1) (1-q)^2 q^k.
    r = torch.tensor(0.7, dtype=torch.double, requires_grad=True)
    cir = dq.QumodeCircuit(1, 'vac', backend='bargmann')
    cir.s(0, r, 0.31)
    cir.set_hardware_model(dqp.HardwareModel().s().submodes(relative_r=[1.0] * 4))
    cir.double()
    cir()
    monkeypatch.setattr(torch, 'rand', lambda size, **kw: torch.full(size, 1 - 2**-23, **kw))
    records, remaining, probability = cir.measure(1, with_state=True, with_prob=True)
    assert records.item() == 36 and remaining is None
    q = r.tanh().square()
    expected = 19 * (1 - q).square() * q**18
    torch.testing.assert_close(probability.squeeze(), expected, rtol=1e-10, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(probability, r), torch.autograd.grad(expected, r), rtol=1e-10, atol=0
    )


def test_submode_pnr_gap_between_coherent_components(monkeypatch):
    # Summing eight equally spaced coherent phases leaves only multiples of eight photons.
    phases = torch.arange(8, dtype=torch.double) * (math.pi / 4)
    a = torch.zeros(1, 8, 1, 1, dtype=torch.cdouble)
    b = (1.5 * torch.exp(1j * phases)).reshape(1, 8, 1)
    c = torch.full((1, 8), 1 / 8, dtype=torch.cdouble)
    state = dq.BargmannState(bargmann.BargmannPolyExp(a, b, c)).to_dm()
    cir = dq.QumodeCircuit(1, state, backend='bargmann', den_mat=True)
    cir.set_hardware_model(dqp.HardwareModel().input(0).submodes([0.6, 0.8j]))
    cir.double()
    cir()
    assert _sample_pnr_count(cir, 0.995, False, monkeypatch) == 8


def test_unresolved_pnr_tail_at_memory_limit(monkeypatch):
    # The budget fits the norm and the first eight bins but not the next doubling.
    psi = torch.zeros(1, 9, dtype=torch.cdouble)
    psi[0, 0], psi[0, 8] = math.sqrt(1 - 2**-50), 2**-25
    cir = dq.QumodeCircuit(1, psi, backend='bargmann', cutoff=9)
    cir()
    monkeypatch.setattr('deepquantum.photonic.bargmann._max_work_bytes', 20 * 1024)
    with pytest.raises(ValueError, match='PNR tail'):
        _sample_pnr_count(cir, 1 - 2**-51, False, monkeypatch)


@pytest.mark.parametrize('backend', ['bargmann', 'gaussian'])
def test_coherent_pnr_tail_matches_poisson(backend):
    cir = dq.QumodeCircuit(2, 'vac', backend=backend, cutoff=2)
    cir.d(1, torch.tensor(2.0, dtype=torch.double), 0.0)
    cir.double()
    cir(detector='threshold')
    torch.manual_seed(12)
    rec, state, p = cir.measure(40, wires=[1], detector='pnrd', with_state=True, with_prob=True)
    n = rec.flatten().to(p)
    assert n.max() > cir.cutoff
    torch.testing.assert_close(p.flatten(), (n * math.log(4.0) - 4.0 - torch.lgamma(n + 1)).exp())
    torch.testing.assert_close(state.norm(), torch.ones_like(n))


@pytest.mark.parametrize('detector', ['pnrd', 'threshold'])
def test_gaussian_count_instruments_return_the_same_native_branch(detector):
    r = torch.tensor(0.67, dtype=torch.double, requires_grad=True)
    cir = dq.QumodeCircuit(2, 'vac', backend='gaussian', cutoff=2)
    cir.s2([0, 1], r, 0.28)
    cir.double()
    cir(is_prob=True, detector='threshold')
    torch.manual_seed(8)
    records, sampled, probabilities = cir.measure(48, wires=[1], detector=detector, with_prob=True, with_state=True)
    assert isinstance(sampled, dq.BargmannState) and sampled.den_mat == (detector == 'threshold')
    q = r.tanh().square()
    assert records.max() >= (2 if detector == 'pnrd' else 1)
    for n in records.unique().tolist():
        rows = (records[0, :, 0] == n).nonzero().flatten()
        selected, p = cir.post_select(1, n, detector=detector, cutoff=1)
        assert isinstance(selected, dq.BargmannState) and selected.den_mat == sampled.den_mat
        conditional_states = sampled._select_batch(rows)
        cutoff = max(n + 1, 4)
        tensor = conditional_states.to_fock(cutoff)
        torch.testing.assert_close(tensor, selected.to_fock(cutoff).expand_as(tensor))
        expected = (1 - q) * q**n if detector == 'pnrd' or n == 0 else q
        torch.testing.assert_close(probabilities[0, rows], expected.expand(len(rows)))
        torch.testing.assert_close(p[0], expected)
        torch.testing.assert_close(selected.norm(), torch.ones_like(p))
        photons = p.new_tensor(n) if detector == 'pnrd' or not n else 1 / (1 - q)
        torch.testing.assert_close(selected.photon_number_mean_var()[0].squeeze(), photons)
        torch.testing.assert_close(
            torch.autograd.grad(probabilities[0, rows[0]], r, retain_graph=True),
            torch.autograd.grad(p, r, retain_graph=True),
        )


def test_gaussian_pnr_purity_is_checked_once_per_output(monkeypatch):
    source = dq.GaussianState(nmode=2).double()
    cir = dq.QumodeCircuit(2, 'vac', backend='gaussian')
    cir.ps(1, 0.3)
    cir.double()
    strict_checks = []
    purity_mask = dq.GaussianState._purity_mask

    def count_checks(cov, rtol=3e-4, atol=3e-4):
        if atol < 3e-4:
            strict_checks.append(atol)
        return purity_mask(cov, rtol, atol)

    monkeypatch.setattr(dq.GaussianState, '_purity_mask', staticmethod(count_checks))
    cir(state=source)
    threshold, _ = cir.post_select(0, 0, detector='threshold')
    assert threshold.den_mat and not strict_checks

    # Mutating the preparation affects the next forward, even when both inputs pass the loose purity test.
    nbar = 1e-6
    source.cov[:, [0, 2], [0, 2]] *= 1 + 2 * nbar
    record, sampled = cir.measure(1, wires=0, with_state=True)
    selected, p = cir.post_select(0, 0)
    assert not record.any() and not sampled.den_mat and not selected.den_mat
    torch.testing.assert_close(p, torch.ones_like(p))
    assert len(strict_checks) == 1

    cir(state=source)
    selected, p = cir.post_select(0, 0)
    assert selected.den_mat and len(strict_checks) == 2
    torch.testing.assert_close(p, torch.full_like(p, 1 / (1 + nbar)), rtol=0, atol=1e-12)


def test_gaussian_counting_preserves_thermal_derivative_at_vacuum():
    occupation = torch.tensor(0.0, dtype=torch.double, requires_grad=True)
    cov = torch.stack([1 + 2 * occupation, occupation.new_ones(())] * 2).diag()[None]
    cir = dq.QumodeCircuit(2, 'vac', backend='gaussian').double()
    cir(state=[cov, cov.new_zeros(1, 4, 1)])
    record, sampled, p = cir.measure(1, wires=0, with_state=True, with_prob=True)
    selected, weight = cir.post_select(0, 0)
    assert record.item() == 0 and selected.den_mat and sampled.den_mat
    for probability in [p, weight]:
        torch.testing.assert_close(
            torch.autograd.grad(probability, occupation, retain_graph=True)[0], -torch.ones_like(occupation)
        )


def test_gaussian_delay_count_memory_order_after_probability_table():
    cir = dq.QumodeCircuit(1, 'vac', backend='gaussian', cutoff=2, detector='threshold')
    cir.d(0, 0.5, 0.1)
    cir.delay(0, ntau=2, inputs=[0.6, 0.27])
    cir.double()
    mean = torch.tensor([0.4, 2.1, 0.3, -0.8], dtype=torch.double).reshape(1, 4, 1)
    memory = [torch.eye(4, dtype=torch.double)[None], mean]
    full = cir(memory=memory)
    # Coherent inputs stay a product. Conditioning either port outcome leaves these loop amplitudes.
    expected = cir.tdm_memory(full)
    table = cir(is_prob=True, memory=memory)
    position, momentum = expected[1][0, :, 0].chunk(2)
    occupations = (position.square() + momentum.square()) * dqp.kappa**2 / dqp.hbar
    for wire, photons in enumerate(occupations):
        vacuum = sum(p for event, p in table.items() if event.state[wire] == 0)
        torch.testing.assert_close(vacuum, (-photons).exp().reshape(1))
    torch.manual_seed(18)
    records, sampled, probs = cir.measure(12, with_prob=True, with_state=True)
    for n in records.unique().tolist():
        native, p = cir.post_select(0, n)
        weight = sum(mass for event, mass in table.items() if event.state[-1] == n)
        rows = (records[0, :, 0] == n).nonzero().flatten()
        torch.testing.assert_close(p, weight)
        torch.testing.assert_close(probs[0, rows], p.expand(len(rows)))
        torch.testing.assert_close(native.quadrature_moments(), tuple(expected))
        for actual, target in zip(sampled._select_batch(rows).quadrature_moments(), expected, strict=True):
            torch.testing.assert_close(actual, target.expand(len(rows), -1, -1))


def test_actual_herald_record_selects_homodyne_angle():
    cir = dq.QumodeCircuit(4, 'vac', backend='bargmann', den_mat=True)
    for signal, tap, r in [(2, 0, 0.55), (3, 1, 0.40)]:
        cir.s(signal, torch.tensor(r, dtype=torch.double), 0.0)
        cir.bs([signal, tap], [torch.tensor(0.45, dtype=torch.double), 0.0])
    cir.double()
    cir()
    torch.manual_seed(27)
    records, state, p = cir.measure(64, wires=[1, 0], detector='threshold', with_state=True, with_prob=True)
    adaptive, fixed = 0.0, 0.0
    for i, j in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        event = records[0].new_tensor([i, j])
        branch, prob = cir.post_select([1, 0], event, detector='threshold')
        phi = [j * math.pi / 2, i * math.pi / 2]
        target = branch.quadrature_moments([0, 1], phi, powers=[(2, 2)])
        adaptive += (prob * target).item()
        fixed += (prob * branch.quadrature_moments([0, 1], 0.0, powers=[(2, 2)])).item()
        rows = (records[0] == event).all(-1).nonzero().flatten()
        assert len(rows) > 0
        observed = state._select_batch(rows).quadrature_moments([0, 1], phi, powers=[(2, 2)])
        torch.testing.assert_close(observed, target.expand_as(observed))
        torch.testing.assert_close(p[0, rows], prob.expand(len(rows)))
    assert adaptive == pytest.approx(0.525343, abs=1e-6)
    assert fixed == pytest.approx(0.254112, abs=1e-6)


def test_threshold_histogram_uses_sorted_labels_and_skips_zero_mass():
    cir = dq.QumodeCircuit(2, [0, 1], backend='bargmann', den_mat=True)
    cir()
    torch.manual_seed(71)
    records, state = cir.measure(7, wires=[1, 0], detector='threshold', with_state=True)
    assert state is None and records.tolist() == [[[1, 0]] * 7]
    assert cir.measure(0, detector='threshold') == {}
    histogram = cir.measure(7, wires=[1, 0], detector='threshold', with_prob=True)
    count, prob = histogram[dq.FockState([0, 1])]
    assert count == 7 and prob.item() == 1.0
    cir = dq.QumodeCircuit(1, torch.zeros(1, 2, 2, dtype=torch.cdouble), backend='bargmann', den_mat=True)
    cir()
    with pytest.raises(ValueError, match='zero-weight'):
        cir.measure(1, detector='threshold', with_state=True)


def test_two_port_records_pair_with_partial_outputs_and_next_control():
    loop = dq.QumodeCircuit(2, 'vac', backend='bargmann', den_mat=True, detector='threshold')
    loop.s(0, 0.52, 0.1)
    loop.d(1, 0.8, -0.2)
    loop.ps(0, encode=True)
    loop.bs([0, 1], [0.42, -0.11])
    loop.delay(0, ntau=2, inputs=[0.7, 0.23])
    loop.double()
    data = torch.tensor([[0.1], [0.57]], dtype=torch.double)
    loop(data)
    torch.manual_seed(25)
    partial, retained, prob = loop.measure(8, wires=[1], with_state=True, with_prob=True)
    assert retained.nmode == 3
    for event in [0, 1]:
        condition, p = loop.post_select(1, event)
        b, s = (partial[:, :, 0] == event).nonzero(as_tuple=True)
        if len(b):
            torch.testing.assert_close(prob[b, s], p[b])
            torch.testing.assert_close(
                retained._select_batch(b * 8 + s).to_fock(1), condition._select_batch(b).to_fock(1)
            )
    rec, mem, p = loop.measure(8, wires=[1, 0], with_state=True, with_prob=True)
    controls = (rec[:, :, 0] != rec[:, :, 1]).reshape(-1, 1).to(data) * (math.pi / 2)
    oracles = {}
    for key in rec.flatten(0, 1).unique(dim=0).tolist():
        oracles[tuple(key)] = loop.post_select([1, 0], key)
    loop(controls, memory=mem)
    q = loop.post_select([0, 1], [0, 0])[1]
    for b in range(2):
        for s in range(8):
            i = 8 * b + s
            branch, weight = oracles[tuple(rec[b, s].tolist())]
            torch.testing.assert_close(p[b, s], weight[b])
            loop(controls[i], memory=branch._select_batch(b))
            torch.testing.assert_close(q[i], loop.post_select([0, 1], [0, 0])[1][0])


@pytest.mark.parametrize('backend', ['bargmann', 'gaussian'])
def test_unresolved_submode_pnr_above_cutoff_matches_weighted_posterior(backend):
    cir = dq.QumodeCircuit(2, 'vac', backend=backend, cutoff=1, den_mat=True)
    cir.s2([0, 1], torch.tensor(0.55, dtype=torch.double), 0.0)
    cir.set_hardware_model(dqp.HardwareModel().s2([0, 1]).submodes(relative_r=[1.0, 0.75]))
    cir.double()
    cir()
    torch.manual_seed(6)
    rec, state, p = cir.measure(12, wires=[1], with_state=True, with_prob=True)
    assert rec.max() > 0 and state.nmode == 2
    for n in rec.unique().tolist():
        ref, weight = cir.post_select(1, n)
        rows = (rec[0, :, 0] == n).nonzero().flatten()
        selected = state._select_batch(rows)
        torch.testing.assert_close(p[0, rows], weight.expand(len(rows)))
        torch.testing.assert_close(selected.norm(), torch.ones_like(p[0, rows]))
        torch.testing.assert_close(selected.to_fock(2), ref.to_fock(2).expand(len(rows), -1, -1, -1, -1))


def test_bargmann_loop_promotes_fresh_vacuum_to_sampled_memory_precision():
    # The built-in vacuum has complex64 buffers. A double gate can produce complex128 conditional memory.
    loop = dq.QumodeCircuit(1, 'vac', backend='bargmann', den_mat=True)
    loop.s(0, torch.tensor(0.4, dtype=torch.double), 0.0)
    loop.delay(0, ntau=1, inputs=[0.6, 0.2])
    loop()
    memory, _ = loop.post_select(0, 1, detector='threshold')
    assert memory.mat_a.dtype == torch.cdouble
    next_state = loop(memory=memory)
    torch.testing.assert_close(next_state.norm(), torch.ones(1, dtype=torch.double))


def test_sampled_unresolved_single_photon_feeds_joint_loop_memory():
    loop = dq.QumodeCircuit(1, 'vac', backend='bargmann', cutoff=2, den_mat=True)
    loop.s(0, torch.tensor(0.2, dtype=torch.double), 0.12)
    loop.delay(0, ntau=1, inputs=[0.5, 0.1])
    loop.set_hardware_model(dqp.HardwareModel().s(0).submodes(relative_r=[1.0, 0.4]))
    loop.double()
    loop()
    torch.manual_seed(173)
    rec, memory, probability = loop.measure(512, with_state=True, with_prob=True)
    row = (rec[0, :, 0] == 1).nonzero()[0, 0]
    branch = memory._select_batch(row)
    # The unresolved single count correlates the two basis modes left in the loop.
    torch.testing.assert_close(branch.to_fock(1).real.reshape(()), probability.new_zeros(()), atol=1e-12, rtol=0)
    loop(memory=branch)
    _, p0 = loop.post_select(0, 0)
    full = loop.global_circuit(2)
    full()
    _, joint = full.post_select(loop.tdm_output_wires(2).flatten(), [1, 0], normalize=False)
    torch.testing.assert_close(probability[0, row] * p0, joint, atol=2e-13, rtol=0)
    torch.testing.assert_close(p0, p0.new_tensor([0.75739548]), atol=1e-7, rtol=0)


@pytest.mark.parametrize('device', ['cpu'] + (['cuda'] if torch.cuda.is_available() else []))
def test_large_joint_pnr_at_default_memory_limit(device):
    r = torch.tensor(0.7, dtype=torch.double, device=device, requires_grad=True)
    cir = dq.QumodeCircuit(3, 'vac', backend='bargmann', den_mat=True, cutoff=2)
    cir.s2([0, 1], r, 0.0)
    cir.set_hardware_model(dqp.HardwareModel().s2().submodes(relative_r=[1.0] * 4))
    cir.double().to(device)()
    state, prob = cir.post_select([0, 1], [40, 40], keep=2)
    assert state.nmode == 4 and state.polyexp.aux_shape == (41, 41)
    q = r.tanh().square()
    expected = math.comb(43, 3) * (1 - q) ** 4 * q**40
    torch.testing.assert_close(prob.squeeze(), expected, atol=0, rtol=1e-11)
    torch.testing.assert_close(state.norm(), torch.ones_like(prob))
    torch.testing.assert_close(torch.autograd.grad(prob, r), torch.autograd.grad(expected, r), atol=0, rtol=1e-11)
    with torch.no_grad():
        _, impossible = cir.post_select([1, 0], [40, 39], keep=2, normalize=False)
        assert impossible.item() == 0


def test_large_joint_pnr_lossy_conditional_coherences_and_followup():
    # For two equal pairs conditioned on 17 photons, the other port is uniform over
    # all splits of 17. Tap off 14 photons. The remaining three are again uniform.
    r, angle, t, phase = torch.tensor([0.71, 0.42, 0.63, -0.23], dtype=torch.double, requires_grad=True).unbind()
    cir = dq.QumodeCircuit(3, 'vac', backend='bargmann', den_mat=True, cutoff=2)
    cir.s2([0, 1], r, 0.0)
    cir.bs([1, 2], [angle, 0.0])
    cir.loss_t(2, t)
    cir.set_hardware_model(dqp.HardwareModel().s2().submodes(relative_r=[1.0, 1.0]))
    cir.double()()
    state, prob = cir.post_select([1, 0], [14, 17], keep=2, submode=0)
    q, transmitted = r.tanh().square(), angle.cos().square()
    expected = 18 * (1 - q).square() * q**17 * math.comb(17, 14) * transmitted**14 * (1 - transmitted) ** 3
    torch.testing.assert_close(prob.squeeze(), expected, atol=0, rtol=2e-11)
    torch.testing.assert_close(state.norm(), torch.ones_like(prob))
    follow = dq.QumodeCircuit(1, state, backend='bargmann')
    follow.d(0, 0.25, phase)
    actual = follow.double()().to_fock(4)[0]
    # Independent binomial thinning of the first retained basis mode, then Fock displacement.
    weights = torch.stack([sum(math.comb(n, m) * t**m * (1 - t) ** (n - m) for n in range(m, 4)) / 4 for m in range(4)])
    matrix = dqp.Displacement([0.25, phase], cutoff=4).double().update_matrix_state()
    reference = (matrix * weights) @ matrix.mH
    torch.testing.assert_close(actual, reference, atol=1e-12, rtol=1e-11)
    params = (r, angle, t, phase)
    torch.testing.assert_close(
        torch.autograd.grad(prob * actual[0, 1].imag, params),
        torch.autograd.grad(expected * reference[0, 1].imag, params),
        atol=0,
        rtol=2e-10,
    )
