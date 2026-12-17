# GKP 资源态与表示转换

`dqp.GKPResource` 保存单模资源、制备概率和来源信息。
理想态使用解析跟踪器，有限能量态使用可以直接传给 `QumodeCircuit` 的 `BargmannState`。

## 选择输入态

以下示例使用真空方差为 1/2 的正交量单位。
导入模块不会修改全局单位。

```python
import math
import torch
import deepquantum.photonic as dqp

dqp.set_hbar(1)
dqp.set_kappa(2**-0.5)

ideal = dqp.GKPResource('+i')
ideal.state.displace(0.12, -0.04)
ideal.state.update_frame(1, 0)
print(ideal.state.sample_modular('q', shots=4))

resource = dqp.GKPResource('+i', squeezing_db=10, orthonormalize=True)
print(resource.state.norm(), resource.quality())
circuit = dqp.QumodeCircuit(1, resource.state)
circuit.ps(0, 0.1)
circuit.to(torch.double)
out = circuit()
print(out.to_fock(32).shape)  # (1, 32)
```

支持 `'0'`、`'1'`、`'+'`、`'-'`、`'+i'`、`'-i'`、`'qunaught'` 和弧度制 Bloch 角 `(theta, phi)`。
与 `dqp.GKPState` 一致，逻辑一态的振幅为 $e^{-i\phi}\sin(\theta/2)$。因此 `'+i'` 对应 `(math.pi / 2, -math.pi / 2)`。
设置 `orthonormalize=True` 可在同一组有限能量码字上使用对称正交化，适合六态过程评估。

省略压缩度和阻尼时，理想态支持格点变换、已知 Pauli 帧和位移跟踪。
模格点读出给出居中的余量、实测奇偶和应用 Pauli 帧后的奇偶。绝对峰编号为 `None`，qunaught 的逻辑奇偶也为 `None`。
需要模拟纯损耗等物理过程时，在制备阶段显式指定正则化，例如 `dqp.GKPResource('0', epsilon_reg=0.1)`。
正则化参数保存在 `metadata['epsilon']`，已经跟踪过的位移和帧不会自动复制到新资源。

有限能量态满足 $\tanh\epsilon=10^{-S/10}$，其中 $S$ 为名义压缩度（dB）。
`amp_cutoff` 控制梳齿包络截断，`cutoff` 控制默认的 Fock 读出维数。
制备使用双精度。`GKPResource` 会拒绝造成系数下溢的降精度操作，直接使用 `resource.state` 或光路时也需保持双精度。
超过双精度可表示范围时会告警，单模资源的 `metadata` 提供 `precision_limited` 与 `components`。
改变截断条件后应复核能量、稳定子和读出收敛。

## 组合资源与转换表示

```python
bell_bs = dqp.qec.gkp_bell(10)
bell_sum = dqp.qec.gkp_bell((10, 12), method='controlled')
print(bell_bs.norm(), bell_sum.norm())

source = dqp.GKPState(theta=0.7, phi=0.2, epsilon=0.1).to(torch.double)
density = dqp.qec.bosonic_to_bargmann(source)
restored = dqp.qec.bargmann_to_bosonic(density)
print(density.norm(), restored.weight.sum(-1))
```

默认 Bell 制备使用两份 qunaught 和平衡分束器。
受控路线对第一份逻辑零态做 Fourier 变换，再以分束器和压缩门实现单位增益 SUM。
两条路线在有限能量下的包络一般不同。

`resource.to_dm('photon_loss')` 返回密度核，保留原态，并将提升原因与分量数写入 `resource.conversions`。
双向转换保留有限高斯和的复均值、复权重及相干交叉项。
若存在辅助求导变量、复协方差或普通浮点权重无法表示的远端干涉项，转换将报错，调用方可继续使用原 Bargmann 核。

## 接入预示态

```python
source = dqp.QumodeCircuit(2, 'vac', backend='bargmann')
source.s2([0, 1], 0.3)
source.to(torch.double)
source()
conditional, p = source.post_select(0, 1, detector='pnrd')
heralded = dqp.GKPResource(conditional, probability=p, event=(1,))
print(heralded.probability, heralded.quality()['photon_mean'])
```

本例的输出是单光子态，用于检查预示事件接口。
`detector='threshold'` 返回密度算符。接口验证模式与归一化，不根据名义 dB 自动认定一种资源适合纠错。
`quality()` 按 q、p 顺序报告稳定子期望、等效峰宽、有效压缩度，并提供光子数均值和方差。峰宽由稳定子模长折算。
评估预示态时可以用 `heralded.quality()['stabilizers'].abs().amin(dim=-1)` 记录两轴中较弱的对比度。
如需筛选，应使用为目标协议标定的阈值，分别记录制备概率和纠错后读数的接受率。

## 离线核对公开层析数据

从 [Xanadu 数据仓库](https://github.com/XanaduAI/xanadu-gkp-data/tree/5a49ea80a3d3776042474a154e335246291ece8c) 取出 `analysis_results.npy`，保存在当前目录即可离线复算。
所用文件的 SHA-256 为 `f8e4f8262310b4339dbc2d5a5eb850d733e122a12c6105c8c29033bb10f9e1a0`。
[实验论文图 3](https://www.nature.com/articles/s41586-025-09044-5) 中的 (3,3,3) 事件对应矩形格，重构已含截至零差探测端的损耗。

```python
import numpy as np

data = np.load('analysis_results.npy', allow_pickle=False)
event = (3, 3, 3)
record = dqp.qec.import_tomography(
    data[event], events=[event], source='Xanadu 5a49ea8',
    reference_plane='homodyne', lattice='rectangular',
)
alpha = 1.86
frequencies = (2 * math.pi / alpha, alpha)
quality = dqp.qec.gkp_quality(record.state, frequencies=frequencies)
print(quality['stabilizers'].abs())  # [[0.2409, 0.2728]]
print(quality['squeezing_db'])       # [[0.4283, 0.8250]]
print(quality['photon_mean'])        # [[5.2299]]
```

可以从原始 Fock 矩阵独立计算两轴边缘分布，再积分核对复稳定子期望。

```python
rho = torch.as_tensor(data[event], dtype=torch.cdouble)
torch.testing.assert_close(record.state.to_fock()[0], rho, atol=1e-10, rtol=0)
x = torch.linspace(-12, 12, 4097, dtype=torch.double)
waves = [math.pi**-0.25 * (-x.square() / 2).exp()]
waves.append(math.sqrt(2) * x * waves[0])
for n in range(1, len(rho) - 1):
    waves.append((math.sqrt(2) * x * waves[n] - math.sqrt(n) * waves[n - 1]) / math.sqrt(n + 1))

for axis, k in enumerate(frequencies):
    phase = (-1j) ** (axis * torch.arange(len(rho), dtype=torch.double))
    basis = torch.stack(waves) * phase[:, None]
    marginal = torch.einsum('ij,ix,jx->x', rho, basis, basis.conj()).real
    observed = torch.trapezoid(marginal * torch.exp(1j * k * x), x)
    torch.testing.assert_close(observed, quality['stabilizers'][0, axis], atol=1e-9, rtol=0)
```

这里的 q/p 峰宽使用原始坐标，有效压缩度按等面积方格换算。
原始矩阵固定为 31×31，扩大积分区间或增加采样点无法恢复截断之外的光子数分量。
本例仅验证源端数据。未校准的矩形格不能直接通过 `record.for_qec()` 进入方格线路。
若需物理适配，须显式模拟适配光路及新增损耗。
没有事件概率时 `record.probability` 保持为 `None`。混合多个事件需给出绝对概率或已知相对权重。
