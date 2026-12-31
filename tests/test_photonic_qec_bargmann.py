"""Physical sampling, record replay and offline GKP decisions."""

import math

import pytest
import torch

import deepquantum as dq
from deepquantum.photonic import qec

pytestmark = pytest.mark.usefixtures('double_precision')


def _check_decisions(ec, record, replay):
    offline = ec.decode(record.samples)
    assert not offline.feedback_applied
    for other in (offline, replay):
        for key in ('samples', 'syndrome', 'peak_index', 'p_error', 'llr'):
            torch.testing.assert_close(getattr(record, key), getattr(other, key))
    torch.testing.assert_close(record.displacement, replay.displacement)


@torch.no_grad()
def test_knill_two_rounds_with_loss_and_fresh_bell_pairs(set_photonic_units):
    set_photonic_units(2.0, 2**-0.5)
    prep = dq.QumodeCircuit(1, 'vac', backend='bargmann')
    prep.gkp(0, label='0', epsilon=0.54, env_cutoff=0.1)
    cir = dq.QumodeCircuit(3, 'vac', backend='bargmann', den_mat=True)
    cir.loss_t(0, 0.96)
    cir.gkp_bell([1, 2], epsilon=0.54, env_cutoff=0.06)
    decoder = qec.GaussianShiftDecoder(sigma=(0.35, 0.40))
    ec = qec.KnillGKP(0, 1, 2, recovery='active', decoder=decoder)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(204)
        cir.set_init_state(prep(), wires=0)
        first, rec1 = ec(cir)
        cir.set_init_state(first, wires=0)
        second, rec2 = ec(cir)
        rng = torch.random.get_rng_state()
        replayed, replay_rec = ec(cir, samples=rec2.samples)
        _check_decisions(ec, rec2, replay_rec)
        assert torch.equal(torch.random.get_rng_state(), rng)
    assert first.nmode == second.nmode == 1 and rec1.output_wire == rec2.output_wire == 0
    assert rec1.feedback_applied and rec2.feedback_applied
    torch.testing.assert_close(second.norm(), torch.ones(1))
    for key in ('mat_a', 'vec_b', 'coeff_c'):
        torch.testing.assert_close(getattr(second, key), getattr(replayed, key))


def test_knill_scales_optical_samples_once(set_photonic_units):
    set_photonic_units(2.0, 2**-0.5)
    ec = qec.KnillGKP(0, 1, 2)
    state = dq.BargmannState([0, 0, 0])
    _, record = ec(state, samples=(1.0, 0.75))
    assert record.samples is record.raw_samples
    torch.testing.assert_close(record.scaled_samples, math.sqrt(2) * record.samples)
    assert record.frame_delta.tolist() == [1, 0]
    assert not record.feedback_applied and not record.displacement.any()
    assert record.p_error is record.llr is None
    assert ec.decode(record.samples).parity.tolist() == [1, 0]


@pytest.mark.parametrize('protocol', [qec.SteaneGKP, qec.KnillGKP])
@pytest.mark.parametrize('backend', ['bosonic', 'bargmann'])
def test_sample_and_replay_with_spectator(protocol, backend):
    prep = dq.QumodeCircuit(4, 'vac', backend=backend)
    prep.s(2, 0.26, 0.1)
    prep.s2([1, 3], 0.23, 0.4)
    prep.bs([0, 1], [0.42, 0.2])
    ec = protocol(2, 0, 1, decoder=qec.GaussianShiftDecoder((0.32, 0.43)))
    joint = prep()
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(25)
        output, record = ec(joint)
        rng = torch.random.get_rng_state()
        replayed, replay = ec(joint, samples=record.samples)
        _check_decisions(ec, record, replay)
        assert torch.equal(torch.random.get_rng_state(), rng)
    assert output.nmode == replayed.nmode == 2
    if backend == 'bosonic':
        output, replayed = output.to_bargmann(), replayed.to_bargmann()
    torch.testing.assert_close(output.to_fock(4), replayed.to_fock(4))


@pytest.mark.parametrize('protocol', [qec.SteaneGKP, qec.KnillGKP])
@pytest.mark.parametrize('wires', [(0, 1, 2), (3, 2, 0)])
def test_bargmann_feedback_matches_native_bosonic(protocol, wires):
    prep = dq.QumodeCircuit(4, 'vac', backend='bosonic')
    prep.gkp(wires[0], label='+i', epsilon=0.62, amp_cutoff=1e-7)
    prep.s(wires[1], 0.2, 0.1)
    prep.s(wires[2], 0.5, 0.25)
    prep.bs(list(wires[1:]), [0.5, 0.1])
    prep.x(6 - sum(wires), 0.3)
    joint = dq.BosonicState(prep())
    settings = {'gain': 0.8} if protocol is qec.SteaneGKP else {'recovery': 'active'}
    ec = protocol(*wires, decoder=qec.GaussianShiftDecoder(0.4), **settings)
    expected, reference = ec(joint, samples=(1.2, -1.4))
    result, record = ec(joint.to_bargmann(), samples=reference.samples)
    assert record.feedback_applied
    _check_decisions(ec, reference, record)
    torch.testing.assert_close(result.to_fock(5), expected.to_bargmann().to_fock(5), atol=1e-9, rtol=0)


@pytest.mark.parametrize('protocol', [qec.SteaneGKP, qec.KnillGKP])
def test_gkp_fixed_samples_preserve_gradients(protocol):
    x = torch.tensor(0.31, requires_grad=True)
    prep = dq.QumodeCircuit(3, 'vac', backend='bargmann')
    prep.x(0, x)
    prep.s2([1, 2], 0.31, 0.1)
    ec = protocol(0, 1, 2, decoder=qec.GaussianShiftDecoder(0.37))

    def observe(samples):
        out, rec = ec(prep, samples=samples)
        return out.quadrature_moments()[1].sum() + rec.p_error.sum()

    raw = torch.tensor([0.2, -0.4], requires_grad=True)
    assert torch.autograd.gradcheck(observe, (raw,))
    assert torch.autograd.grad(observe(raw), x)[0].abs() > 0
    split = ec.decode(tuple(raw.unbind()))
    torch.testing.assert_close(
        torch.autograd.grad(split.llr.sum(), raw)[0], torch.autograd.grad(ec.decode(raw).llr.sum(), raw)[0]
    )


@pytest.mark.parametrize('protocol', [qec.SteaneGKP, qec.KnillGKP])
def test_invalid_samples_rejected_before_preparation(protocol):
    prep = dq.QumodeCircuit(3, 'vac', backend='bargmann')
    ec = protocol(0, 1, 2)
    for samples in ([1.0], [math.inf, 0.0], [0.1j, 0.0], [True, False], [True, 0.5], [[0.1, 0.2]]):
        with pytest.raises(ValueError, match='samples'):
            ec(prep, samples=samples)
        with pytest.raises(ValueError, match='samples'):
            ec.decode(samples)
    assert prep.state is None
    with pytest.raises(ValueError, match='decoder'):
        protocol(0, 1, 2, decoder='hard')
