import torch

import deepquantum as dq


def test_qubit_channel_mixed_precision():
    t = torch.tensor(0.35, dtype=torch.double, requires_grad=True)
    cir = dq.QubitCircuit(1, den_mat=True)
    # X and Y each flip the bit with probability sin(t)**2 / 2.
    cir.pauli(0, [torch.pi / 2 - t, t, t, torch.pi / 2 - t])
    cir.observable(0)
    cir()
    z = cir.expectation().squeeze()
    torch.testing.assert_close(z, (2 * t).cos(), atol=1e-12, rtol=0)
    torch.testing.assert_close(torch.autograd.grad(z, t)[0], -2 * (2 * t).sin(), atol=1e-12, rtol=0)


def test_qubit_channel():
    cir = dq.QubitCircuit(2, den_mat=True)
    cir.hlayer()
    cir.bit_flip(0)
    cir.phase_flip(1)
    cir.depolarizing(0)
    cir.pauli(1)
    cir.amp_damp(0)
    cir.phase_damp(1)
    cir.gen_amp_damp(0)
    assert torch.allclose(torch.trace(cir()), torch.tensor(1.0) + 0j)
