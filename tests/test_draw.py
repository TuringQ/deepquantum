"""Regression tests for the native circuit diagrams."""

from collections import defaultdict
from copy import deepcopy
from io import BytesIO
from math import pi
from xml.etree import ElementTree as ET

import pytest
import torch
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.image import imread
from svgwrite import Drawing

import deepquantum as dq
import deepquantum.photonic as dqp


def _nodes(svg, attribute):
    return [node for node in ET.fromstring(svg.tostring()).iter() if attribute in node.attrib]


def _ops(svg):
    return [(g.get('data-op'), g.get('data-wires'), int(g.get('data-col'))) for g in _nodes(svg, 'data-op')]


def _unrolled_labels(svg):
    return [int(t.find('{*}tspan').text) for t in ET.fromstring(svg.tostring()).iterfind('.//{*}text') if t.text == 'u']


@pytest.mark.parametrize('photonic', [False, True])
def test_shared_figure_and_png_defaults(tmp_path, photonic):
    if photonic:
        circuit = dq.QumodeCircuit(2, 'vac', backend='gaussian')
        circuit.bs([0, 1], [pi / 4, 0])
    else:
        circuit = dq.QubitCircuit(2)
        circuit.cnot(0, 1)

    with rc_context({'savefig.format': 'svg'}):
        fig = circuit.draw()
        assert isinstance(fig, Figure)
        png = fig._repr_png_()
        assert png.startswith(b'\x89PNG\r\n\x1a\n')
        pixels = imread(BytesIO(png), format='png')
        assert pixels[:, :, :3].min() < 0.5
        assert isinstance(circuit.draw(filename=tmp_path / 'circuit'), Figure)
        assert (imread(tmp_path / 'circuit.png') == pixels).all()
        path = tmp_path / 'circuit.png'
        circuit.draw(filename=path)
        assert (imread(path) == pixels).all()

    ax = Figure().subplots()
    assert circuit.draw(ax=ax) is ax.figure
    assert isinstance(circuit.draw(output='mpl'), Figure)
    svg = circuit.draw(filename=tmp_path / 'circuit.svg')
    assert isinstance(svg, Drawing)
    assert svg.tostring() == circuit.draw(output='svg').tostring()
    assert circuit.draw(filename=tmp_path / 'circuit.txt') == circuit.draw(output='text')
    assert isinstance(circuit.draw(filename=tmp_path / 'circuit.pdf'), Figure)
    assert (tmp_path / 'circuit.pdf').read_bytes().startswith(b'%PDF')
    with pytest.raises(ValueError, match='svg'):
        circuit.draw(output='svg', filename=path)
    assert (imread(path) == pixels).all()


def test_draw_defaults_and_file_outputs(tmp_path):
    q = dq.QubitCircuit(2)
    q.h(0)
    q.cnot(0, 1)
    state = q()
    q.measure(wires=[1], shots=1)
    qasm = q.qasm()
    fig = q.draw(filename=tmp_path / 'qubits.png')
    assert isinstance(fig, Figure)
    assert (tmp_path / 'qubits.png').read_bytes().startswith(b'\x89PNG')
    assert _ops(q.draw('svg')) == [('H', '0', 0), ('CNOT', '0,1', 1), ('M', '1', 2)]
    assert q.qasm() == qasm
    torch.testing.assert_close(state, q.state)

    p = dq.QumodeCircuit(2, 'vac', backend='gaussian')
    p.ps(1, pi / 2)
    p.homodyne_x(0)
    path = tmp_path / 'modes.svg'
    svg = p.draw(path, False)
    assert isinstance(svg, Drawing)
    assert ET.parse(path).getroot().get('viewBox') == ET.fromstring(svg._repr_svg_()).get('viewBox')
    assert _ops(svg) == [('PS', '1', 0), ('HD', '0', 1)]
    ax = Figure().subplots()
    assert p.draw(output='mpl', ax=ax) is ax.figure
    assert any(t.get_text() == 'θ=π/2' for t in ax.texts)
    text = p.draw(output='text', filename=tmp_path / 'modes.txt')
    assert text == (tmp_path / 'modes.txt').read_text().rstrip()
    assert 'HD φ=0' in text and 'PS θ=π/2' in text


def test_mixed_spans_use_disjoint_rows_and_align_partial_readout():
    q = dq.QubitCircuit(6)
    q.h(1)
    q.cx(2, 0)
    q.ry(3, pi / 4)
    q.rzz([4, 5], -pi / 3)
    q.x(1)
    q.measure(wires=[1, 5])
    svg = q.draw('svg')
    assert _ops(svg) == [
        ('H', '1', 0),
        ('Ry', '3', 0),
        ('Rzz', '4,5', 0),
        ('CNOT', '2,0', 1),
        ('X', '1', 2),
        ('M', '1', 3),
        ('M', '5', 3),
    ]
    assert 'θ=−π/3' in svg.tostring()
    assert 'θ=' not in q.draw('svg', show_params=False).tostring()
    assert _ops(q.draw('svg', fold=2)) == _ops(svg)
    assert q.draw('text', fold=2).count('q0:') == 2


def test_control_and_target_order_without_qasm(monkeypatch):
    q = dq.QubitCircuit(5)
    q.toffoli(4, 0, 1)
    q.ccx(4, 0, 1)
    q.fredkin(2, 4, 1)
    q.cswap(2, 4, 1)
    q.rx(1, pi / 6, controls=[4, 0], condition=True)
    q.any(torch.eye(4, dtype=torch.cfloat), [3, 0], name='U<&>', controls=2)
    monkeypatch.setattr(q, '_qasm', lambda: pytest.fail('drawing must not serialize the circuit'))
    groups = _nodes(q.draw('svg'), 'data-op')
    assert [(g.get('data-op'), g.get('data-wires'), g.get('data-controls')) for g in groups] == [
        ('Toffoli', '4,0,1', '2'),
        ('Toffoli', '4,0,1', '2'),
        ('CSWAP', '2,4,1', '1'),
        ('CSWAP', '2,4,1', '1'),
        ('Rx', '4,0,1', '2'),
        ('U<&>', '2,3,0', '1'),
    ]
    assert groups[4].find('.//*[@stroke-dasharray]') is not None
    assert [p.get('data-wire') for p in groups[-1].findall('.//*[@data-port]')] == ['3', '0']


@pytest.mark.parametrize('name', ['rxx', 'ryy', 'rzz', 'rxy', 'iswap'])
def test_symmetric_qubit_ports_and_control(name):
    q = dq.QubitCircuit(4)
    gate = getattr(q, name)
    if name == 'iswap':
        gate([3, 0], controls=1)
    else:
        gate([3, 0], pi / 3, controls=1)
    (group,) = _nodes(q.draw('svg'), 'data-op')
    ports = group.findall('.//*[@data-port]')
    assert [p.get('data-wire') for p in ports] == ['3', '0']
    for port in ports:
        box = port.find('{*}rect')
        assert box is not None and box.get('width') == box.get('height')
        assert port.find('{*}text') is None
    (control,) = group.findall('.//{*}circle')
    assert control.get('fill') not in (None, 'none', '#ffffff')
    text = q.draw('text', show_params=False)
    assert text.count(f'[{group.get("data-op")}]') == 2 and text.count('●') == 1


def test_conditional_and_ordered_qubit_ports():
    q = dq.QubitCircuit(4)
    q.rzz([0, 3], -pi / 3, controls=[1, 2], condition=True)
    q.rbs([3, 0], pi / 4)
    rzz, rbs = _nodes(q.draw('svg', reverse_bits=True), 'data-op')
    assert rzz.find('.//*[@stroke-dasharray]') is not None
    assert [p.get('data-wire') for p in rzz.findall('.//*[@data-port]')] == ['0', '3']
    ports = rbs.findall('.//*[@data-port]')
    assert [(p.get('data-wire'), p.find('{*}text').text) for p in ports] == [('3', '0'), ('0', '1')]
    text = q.draw('text', show_params=False)
    assert text.count('[M]') == 2 and text.count('[Rzz]') == 2
    assert '[0:RBS]' in text and '[1:RBS]' in text


def test_hidden_barriers_keep_dependencies_and_ignore_idle_wires():
    q = dq.QubitCircuit(4)
    q.h(0)
    q.h(0)
    q.barrier()
    q.x(3)
    assert _ops(q.draw('svg', idle_wires=False))[-2:] == [('Barrier', '0,3', 2), ('X', '3', 3)]
    assert _ops(q.draw('svg', plot_barriers=False))[-1] == ('X', '3', 2)
    assert 'q1:' not in q.draw('text', idle_wires=False)


def test_reversed_adjacent_bs_retains_port_order():
    p = dq.QumodeCircuit(2, 'vac')
    p.bs([0, 1], [pi / 4, 0])
    p.bs([1, 0], [pi / 4, 0])
    normal, reversed_bs = _nodes(p.draw(output='svg'), 'data-op')
    assert not normal.findall('.//*[@data-port]')
    assert [port.get('data-wire') for port in reversed_bs.findall('.//*[@data-port]')] == ['1', '0']


def test_qubit_layers_channels_and_combined_gate():
    q = dq.QubitCircuit(3, den_mat=True)
    q.hlayer()
    q.barrier()
    q.add(dq.CombinedSingleGate([dq.Rx(pi / 2), dq.PauliX()]), wires=2, controls=0)
    q.bit_flip(1, pi / 4)
    q.pauli(2, [pi / 2] * 4)
    ops = _ops(q.draw('svg'))
    assert ops[:3] == [('H', str(i), 0) for i in range(3)]
    assert ops[3:6] == [('Barrier', '0,1,2', 1), ('Rx', '0,2', 2), ('CNOT', '0,2', 3)]
    text = q.draw('text', plot_barriers=False)
    assert '┊' not in text and 'BitFlip p=0.50' in text and 'px=0.25' in text
    reset = dq.QubitCircuit(3)
    reset.reset([0, 2])
    assert _ops(reset.draw('svg')) == [('Reset', '0', 0), ('Reset', '2', 0)]


def test_draw_reads_current_angles_without_changing_gradients():
    q = dq.QubitCircuit(2)
    q.ry(1, 0.0, encode=True)
    q.observable(1)
    data = torch.tensor([pi / 3], requires_grad=True)
    q(data)
    angle = q.encoders[0].theta
    assert 'θ=π/3' in q.draw('text', idle_wires=False)
    assert q.encoders[0].theta is angle
    assert q.draw('text', reverse_bits=True).startswith('q1:')
    assert 'θ=−π/3' in q.inverse().draw('text')
    torch.testing.assert_close(torch.autograd.grad(q.expectation().sum(), data)[0], -data.sin())
    q.encode(torch.tensor([pi / 4]))
    assert 'θ=π/4' in q.draw('text')
    q.u3(0, [pi / 2, pi / 4, pi / 6])
    assert 'θ=−π/2 φ=−π/6 λ=−π/4' in q.inverse().draw('text')


@pytest.mark.parametrize('first,side', [(True, 'in'), (False, 'out')])
def test_coupler_waveguides_and_reversed_mzi_ports(first, side):
    p = dq.QumodeCircuit(4, 'vac', backend='gaussian')
    p.mzi([2, 1], [pi / 4, pi / 6], phi_first=first)
    p.ps(0, pi / 3)
    p.mzi([3, 0], [pi / 3, pi / 4], phi_first=first)
    p.s(2, 0.5)
    svg = p.draw(output='svg')
    near, phase, far, squeeze = _nodes(svg, 'data-op')
    assert [g.get('data-col') for g in (near, phase, far, squeeze)] == ['0', '0', '1', '2']
    assert [g.get('data-wire') for g in _nodes(svg, 'data-port')] == ['3', '0']
    assert [(g.get('data-phase'), g.get('data-wire')) for g in _nodes(svg, 'data-phase')] == [(side, '2'), (side, '3')]
    paths = near.findall('{*}path')
    assert len(paths) == 4 and all('C' in path.get('d') for path in paths)
    face = near.find('{*}rect')
    marker = near.find('.//*[@data-phase]/{*}rect')
    assert (float(marker.get('x')) < float(face.get('x'))) == first
    assert float(marker.get('y')) > float(face.get('y'))
    assert phase.find('{*}rect').get('rx') == squeeze.find('{*}rect').get('rx')


def test_photonic_parameters_distinguish_fixed_and_trainable_phases():
    p = dq.QumodeCircuit(2, 'vac', backend='gaussian')
    p.bs_theta([0, 1], pi / 6)
    p.bs_phi([0, 1], 0)
    p.bs_rx([0, 1], pi / 3)
    p.s(0, 0.3, 0)
    p.add(dqp.Squeezing([0.3, 0], nmode=2, wires=1, requires_grad=True))
    p.opa(0, 0.3, 0, 0.5, convention='db')
    p.d_channel(1, 0.2, pi / 4, 0.9)
    brief = p.draw(output='text', fold=-1)
    assert 'BSθ θ=π/6]' in brief and 'BSφ φ=0]' in brief and 'BS-RX θ=π/3' in brief
    assert 'S r=0.30]' in brief and 'S r=0.30 θ=0]' in brief
    assert 'dB=0.50' in brief and 'Dch amp=0.20 φ=π/4 T=0.90' in brief
    full = p.draw(output='text', show_params='all')
    assert 'BSθ θ=π/6 φ=π/2' in full and 'BSφ θ=π/4 φ=0' in full
    assert 'φ=' not in p.draw(output='svg', show_params=False).tostring()


def test_tdm_layout_matches_global_wires_and_loop_periods(monkeypatch):
    p = dq.QumodeCircuit(2, 'vac', backend='gaussian')
    p.bs([0, 1], [pi / 4, 0])
    p.delay(0, 2, [pi / 6, pi / 3], loop_gates=[dqp.PhotonLoss(0.8, convention='t')])
    p.loss_t(1, 0.9)
    p.delay(1, 3, [pi / 4, pi / 6], convention='mzi')
    p.homodyne_x(0)
    p.homodyne_p(1)
    physical = p.draw(output='svg').tostring()
    assert 'N=2' in physical and 'N=3' in physical and 'T=0.80' in physical
    reference = p.global_circuit(4)
    monkeypatch.setattr(p, 'global_circuit', lambda *args: pytest.fail('drawing must not build a global state'))
    single = p.draw(output='svg', unroll=True)
    assert _ops(single) == _ops(p.draw(output='svg', nstep=1))
    assert _unrolled_labels(single) == list(range(7))
    assert not _nodes(single, 'data-step')
    assert 't +' not in single.tostring()
    assert 't +' not in p.draw(unroll=True, output='text')
    labels = [text.get_text() for text in p.draw(nstep=1).axes[0].texts if 'τ' in text.get_text()]
    assert labels == ['2τ', '3τ']
    expanded = p.draw(output='svg', nstep=4, fold=-1)
    assert _unrolled_labels(expanded) == list(range(reference.nmode))
    assert [g.find('{*}text').text for g in _nodes(expanded, 'data-step')] == ['t', 't + τ', 't + 2τ', 't + 3τ']
    assert [ws for name, ws, _ in _ops(expanded) if name == 'BSθ'] == ['0,2', '1,7', '0,9', '1,11']
    assert [ws for name, ws, _ in _ops(expanded) if name == 'MZI-TP'] == ['3,6', '4,8', '5,10', '3,12']
    for svg in (single, expanded):
        assert [(g.get('data-loop'), g.find('{*}text').text) for g in _nodes(svg, 'data-loop')] == [
            ('0,1', '2τ'),
            ('3,4,5', '3τ'),
        ]
        assert not _nodes(svg, 'data-stop')
        assert not _nodes(svg, 'data-next')
        assert '↔' not in svg.tostring() and 'Readout' not in svg.tostring()
    assert [op.wires for op in p.draw_circuit.ops] == [
        op.wires for op in reference.operators if not isinstance(op, dqp.Barrier)
    ]
    assert [int(ws) for name, ws, _ in _ops(expanded) if name == 'HD'] == p.tdm_output_wires(4).flatten().tolist()
    assert p.state is None and p.draw(output='svg').tostring() == physical


def test_tdm_wrapping_keeps_parallel_loops_and_only_the_current_spatial_wires():
    p = dq.QumodeCircuit(6, 'vac', backend='gaussian')
    for wire, period in enumerate([1, 2, 3, 1, 2, 3]):
        p.s(wire, 0.35, 0)
        p.delay(wire, period, [pi / 4, pi / 6], convention='mzi' if wire % 2 else 'bs')
        p.homodyne_x(wire)
    full = p.draw(output='svg', nstep=4, fold=-1)
    wrapped = p.draw(output='svg', nstep=4)
    assert _unrolled_labels(full) == list(range(36))
    panels = _nodes(wrapped, 'data-step')
    assert [panel.get('data-step') for panel in panels] == ['0', '1', '2', '3']
    assert wrapped['width'] < full['width']
    outputs = p.tdm_output_wires(4).tolist()
    rows = _unrolled_labels(wrapped)
    assert len(rows) == 4 * 18
    for i, spatial in enumerate(outputs):
        ports = dict(zip(outputs[0], spatial, strict=True))
        assert rows[i * 18 : (i + 1) * 18] == [ports.get(w, w) for w in range(18)]
        couplers = panels[i].findall('.//*[@data-kind="coupler"]')
        assert len(couplers) == 6 and len({g.get('data-col') for g in couplers}) == 1
        assert [int(g.get('data-wires')) for g in panels[i].findall('.//*[@data-op="HD"]')] == spatial

    def traces(svg):
        result = defaultdict(list)
        for op in _nodes(svg, 'data-op'):
            for wire in op.get('data-wires').split(','):
                result[wire].append(op.find('{*}title').text)
        return result

    assert traces(full) == traces(wrapped)


def test_tdm_manual_fold_preserves_all_wires_and_gate_order():
    p = dq.QumodeCircuit(2, 'vac', backend='gaussian')
    p.delay(0, 2, [pi / 4, 0])
    p.barrier()
    p.homodyne_p(1)
    p.homodyne_x(0)
    full = p.draw(nstep=3, output='svg', fold=-1)
    assert _ops(p.draw(nstep=3, output='svg')) == _ops(full)
    folded = p.draw(nstep=3, output='svg', fold=2)
    assert _ops(folded) == _ops(full)
    npanels = 1 + max(column for _, _, column in _ops(full)) // 2
    assert npanels > 1 and _unrolled_labels(folded) == list(range(8)) * npanels
    assert [int(ws) for name, ws, _ in _ops(folded) if name == 'HD'] == [3, 2, 5, 4, 7, 6]


def test_tdm_single_loop_and_serial_loops_keep_wire_order_and_periods():
    p = dq.QumodeCircuit(1, 'vac', backend='gaussian')
    p.delay(0, 3, [pi / 4, 0], convention='mzi')
    single = p.draw(unroll=True, output='svg')
    assert _unrolled_labels(single) == [0, 1, 2, 3]
    assert [g.get('data-period') for g in _nodes(single, 'data-loop')] == ['3']
    lines = p.draw(unroll=True, output='text').splitlines()
    assert lines[0].startswith('3τ ┌ u0:') and all(line.endswith('─') for line in lines)
    assert [s.split(':')[0][-2:] for s in lines] == ['u0', 'u1', 'u2', 'u3']
    p.delay(0, 1, [pi / 4, 0])
    serial = p.draw(unroll=True, output='svg')
    assert _unrolled_labels(serial) == [0, 1, 2, 3, 4]
    assert [g.get('data-loop') for g in _nodes(serial, 'data-loop')] == ['0', '1,2,3']
    assert [g.get('data-period') for g in _nodes(serial, 'data-loop')] == ['1', '3']
    assert 't +' not in serial.tostring()


def test_tdm_drawing_refreshes_encoded_buffers_without_modifying_the_circuit():
    p = dq.QumodeCircuit(1, 'vac', backend='gaussian')
    p.delay(0, 2, encode=True)
    p.homodyne_x(0)
    data = torch.tensor([pi / 4, pi / 6], requires_grad=True)
    p.encode(data)
    assert 'θ=π/4' in p.draw(output='svg', nstep=3).tostring()
    assert p.operators[0].wires == [0] and p.measurements[0].wires == [0]
    other = deepcopy(p)
    other.encode(torch.tensor([pi / 3, pi / 2]))
    assert 'θ=π/3' in other.draw(output='svg', nstep=3).tostring()
    torch.testing.assert_close(torch.autograd.grad(p.operators[0].theta.sum(), data)[0], torch.tensor([1.0, 0.0]))


def test_fold_keeps_column_centers_aligned_across_panels():
    q = dq.QubitCircuit(1)
    q.h(0)
    q.rx(0, pi / 2)
    q.u3(0, [pi / 2, pi / 6, -pi / 4])
    q.x(0)
    boxes = [op.find('{*}rect') for op in _nodes(q.draw('svg', fold=2), 'data-op')]
    centers = [float(box.get('x')) + float(box.get('width')) / 2 for box in boxes]
    assert centers[:2] == centers[2:]


def test_empty_and_wrapped_circuits():
    p = dq.QumodeCircuit(2, 'vac')
    assert len(_ops(p.draw(output='svg', unroll=True))) == 0
    q = dq.QubitCircuit(1)
    assert 'q0:' in q.draw('text')
    for _ in range(36):
        q.h(0)
    single = q.draw('svg', fold=-1)
    wrapped = q.draw('svg')
    assert _ops(single) == _ops(wrapped)
    assert wrapped['height'] > single['height'] and wrapped['width'] < single['width']
    assert q.draw('svg', scale=2)['width'] == 2 * wrapped['width']
    for keyword, value in [('scale', 0), ('show_params', 'unknown'), ('output', 'latex'), ('fold', 0), ('nstep', -1)]:
        with pytest.raises(ValueError, match=keyword):
            p.draw(**{keyword: value})
    with pytest.raises(ValueError, match='delay loop'):
        p.draw(nstep=2)
