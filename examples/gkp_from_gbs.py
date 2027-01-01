# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Prepare GKP states with Gaussian Boson Sampling
#
# Counting photons on all output modes but one of a Gaussian Boson Sampling circuit leaves a non-Gaussian state on the last mode.
# With suitable squeezing and interference, this state approximates a finite-energy GKP state.
#
# See https://arxiv.org/abs/1902.02323

# %%
import math

import deepquantum as dq
import deepquantum.photonic as dqp
import torch

torch.set_default_dtype(torch.float64)

# %% [markdown]
# ## Get the conditional state
#
# `dqp.gkp_from_gbs` runs a stored circuit, detects its photon numbers and returns the normalized state with the success probability.

# %%
state, prob = dqp.gkp_from_gbs(preset='5m_2222')
print(f'Success probability: {prob.item():.3e}')

# %% [markdown]
# ## Compare with a GKP state
#
# Detecting eight photons in total gives a state with even parity.
# Its target is logical 0 with a damping `epsilon`, which corresponds to a squeezing of about 8.9 dB.
# Both states are pure, so their fidelity follows from the Fock amplitudes.

# %%
epsilon = 0.13033
cutoff = 60
target = dq.GKPStateBargmann(0, 0, epsilon=epsilon).to_fock(cutoff)[0]
target = target / target.norm()


def fidelity(state):
    return (target.conj() * state.to_fock(cutoff)[0]).sum().abs() ** 2


print(f'Target squeezing: {-10 * math.log10(math.tanh(epsilon)):.1f} dB')
print(f'Fidelity: {fidelity(state).item():.4f}')

# %% [markdown]
# ## Optimize the circuit
#
# Build the same circuit with `requires_grad=True` to get independent parameters for the squeezers, the MZIs and the output phases.
# The loss rewards both the fidelity and the success probability.
# The squeezing is not bounded here, so add a penalty when the hardware limits it.

# %%
cir = dq.GaussianBosonSampling(preset='5m_2222', backend='bargmann', requires_grad=True)
optimizer = torch.optim.Adam(cir.parameters(), lr=2e-3)
wires, photons = [0, 1, 2, 3], [2, 2, 2, 2]

for step in range(101):
    optimizer.zero_grad()
    cir()
    state, prob = cir.post_select(wires, photons)
    f = fidelity(state)
    if step % 20 == 0:
        print(f'step {step:3d}  fidelity {f.item():.4f}  probability {prob.item():.3e}')
    loss = -(f + 0.05 * prob.log10()).sum()
    loss.backward()
    optimizer.step()


# %% [markdown]
# ## Start from another circuit
#
# `load_preset` resets the same parameter objects to another preset with the same number of modes.
# Create a new optimizer to discard the old momenta.
# The preset `5m_2222_lowsq` needs less squeezing, at the cost of a lower success probability.

# %%
def max_squeezing(cir):
    return max(gate.r.abs().item() for gate in cir.operators if isinstance(gate, dqp.Squeezing)) * 20 / math.log(10)


for name in ('5m_2222', '5m_2222_lowsq'):
    cir.load_preset(name)
    cir()
    state, prob = cir.post_select(wires, photons)
    print(f'{name}: {max_squeezing(cir):.1f} dB, fidelity {fidelity(state).item():.4f}, probability {prob.item():.3e}')
optimizer = torch.optim.Adam(cir.parameters(), lr=2e-3)

# %% [markdown]
# ## Add photon loss
#
# The Bargmann backend needs `den_mat=True` for a circuit with loss.
# Gates added after construction act on the output of the interferometer.

# %%
cir = dq.GaussianBosonSampling(preset='5m_2222', backend='bargmann', den_mat=True)
for wire in range(cir.nmode):
    cir.loss_t(wire, 0.98)
cir()
state, prob = cir.post_select(wires, photons)
print(f'Success probability with 2% loss: {prob.item():.3e}')
