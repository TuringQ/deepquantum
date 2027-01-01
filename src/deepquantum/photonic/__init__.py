"""Photonic Module"""

from . import (
    ansatz,
    channel,
    circuit,
    decompose,
    distributed,
    draw,
    gate,
    gradient,
    hafnian_,
    hardware,
    kensingtonian_,
    mapper,
    measurement,
    moments,
    operation,
    qmath,
    state,
    tdm,
    torontonian_,
    utils,
)
from .ansatz import Clements, GaussianBosonSampling, GraphGBS, gkp_from_gbs
from .bargmann import BargmannPolyExp, set_bargmann_memory_limit
from .channel import DisplacementChannel, OPA, PhotonLoss
from .circuit import DistributedQumodeCircuit, QumodeCircuit
from .decompose import UnitaryDecomposer
from .draw import DrawClements
from .gate import (
    Barrier,
    BeamSplitter,
    BeamSplitterPhi,
    BeamSplitterSingle,
    BeamSplitterTheta,
    ControlledX,
    ControlledZ,
    CrossKerr,
    CubicPhase,
    DelayBS,
    DelayMZI,
    Displacement,
    DisplacementMomentum,
    DisplacementPosition,
    Kerr,
    MZI,
    PhaseShift,
    QuadraticPhase,
    Squeezing,
    Squeezing2,
    UAnyGate,
)
from .gradient import transmittance_grad
from .hafnian_ import hafnian
from .hardware import GaussianNoise, HardwareModel, Loss
from .kensingtonian_ import kensingtonian
from .mapper import UnitaryMapper
from .measurement import GeneralBosonic, Generaldyne, Homodyne, PhotonNumberResolvingBosonic
from .qmath import (
    cv_to_wigner,
    delay_coefficients,
    fock_to_wigner,
    group_probabilities,
    ladder_to_quadrature,
    permanent,
    quadrature_to_ladder,
    schur_anti_symm_even,
    sqrtm_herm,
    takagi,
    williamson,
    xpxp_to_xxpp,
    xxpp_to_xpxp,
)
from .source import SinglePhotonSource, Submodes, ThermalSource
from .state import (
    BargmannState,
    BosonicState,
    CatState,
    DistributedFockState,
    FockState,
    FockStateBosonic,
    GKPStateBargmann,
    GKPStateBosonic,
    GaussianState,
    QunaughtStateBargmann,
    QunaughtStateBosonic,
)
from .submode import SubmodeResult
from .tdm import QumodeCircuitTDM
from .torontonian_ import torontonian
from .utils import set_chunk_budget, set_hbar, set_kappa, set_perm_chunksize

hbar = 2
kappa = 2 ** (-0.5)

perm_chunksize_dict = {}
