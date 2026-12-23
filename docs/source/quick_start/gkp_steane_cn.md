# 方格 GKP 的单轮 Steane 纠错

`SteaneGKP` 接收已经制备好的 Bosonic 联合态，按 q、p 顺序各做一次条件零差测量及反馈。
两路辅助模随后移除，剩余联合态可以交给下一段光路。
`GKPRecord` 保留这一轮的测量和判决数据，实验读数也可直接送入 `gkp_decode`。

## 运行一轮纠错

DeepQuantum 默认使用 $\hbar=2$、$\kappa=1/\sqrt{2}$。本例保留这些设置。
QEC 始终用 $\hbar=1$、$\kappa=1/\sqrt{2}$ 表示读数、综合征、反馈建议和格距，真空方差为 $1/2$。
`SteaneGKP` 在测量后将读数转成 QEC 单位，反馈时将位移转回原生单位。光路中的联合态始终保留原生单位。

数据模 0 先经历功率透射率为 0.8 的损耗，模 1 为逻辑加态，模 2 为逻辑零态。
三模的制备和输入损耗都在纠错之前完成。

```python
import math

import torch

import deepquantum as dq
import deepquantum.photonic as dqp
from deepquantum.photonic import qec

torch.manual_seed(27)
cir = dq.QumodeCircuit(3, 'vac', backend='bosonic')
params = dict(phi=0.0, epsilon=0.32, amp_cutoff=0.005)
cir.gkp(0, theta=0.0, **params)
cir.gkp(1, theta=math.pi / 2, **params)
cir.gkp(2, theta=0.0, **params)
cir.loss_t(0, 0.8)

ec = qec.SteaneGKP(data_wire=0, q_ancilla_wire=1, p_ancilla_wire=2)
joint = cir()
state, record = ec(joint)

assert state.nmode == 1
assert record.samples.shape == (2,)
assert record.hbar == 1 and record.spacing == math.sqrt(math.pi)
assert (record.source_hbar, record.source_kappa) == (dqp.hbar, dqp.kappa)
print(record.samples, record.syndrome, record.displacement)
print(record.spacing, record.gain)
```

输入可以是 `cir()` 返回的 `[cov, mean, weight]` 或 `BosonicState`。
首版每次处理一个联合态，采样一对读数。
模式编号按输入顺序从 0 开始，三个编号须不同。
如果输入还含参考模，输出保留这些模和数据模之间的条件关联，按删除两个辅助模后的原相对顺序排列。

q 步从数据模到加态辅助模施加增益 $+1$ 的 SUM，测量该辅助模的 q。
对这次读数对应的条件态校正 q 后，p 步从零态辅助模到数据模施加增益 $-1$ 的 SUM，测量零态辅助模的 p，再校正 p。
返回态已经施加了记录中的理想位移，可以直接接续光路。
`record.native_displacement` 给出已施加的原生位移，接续时切勿再次施加。

```python
tail = dq.QumodeCircuit(1, state)
tail.ps(0, 0.2)
cov, mean, weight = tail()
assert cov.shape[-2:] == (2, 2)
```

## 用相同的判决规则回放读数

`samples`、`syndrome` 和 `displacement` 在单轮结果中均按 `(q, p)` 排列。
`spacing` 为逻辑格距 $L$，`gain` 为无量纲反馈增益 $c$，默认值为 1。
读数 $y$ 应已完成探测器增益、偏置和参考面的校准。
综合征与位移满足

$$
r=y-L\left\lfloor y/L+1/2\right\rfloor,\qquad
-L/2\le r<L/2,\qquad \Delta=-c\,r .
$$

```python
replay = qec.gkp_decode(record.samples, spacing=record.spacing, gain=record.gain)
torch.testing.assert_close(replay.displacement, record.displacement)

# 直接回放原始读数时提供源端单位。格距仍然使用 QEC 单位。
raw_replay = qec.gkp_decode(
    record.raw_samples, spacing=record.spacing, gain=record.gain,
    source_hbar=record.source_hbar, source_kappa=record.source_kappa,
)
torch.testing.assert_close(raw_replay.displacement, record.displacement)

# 一条独立的实验记录，已换算到真空方差为 1/2 的单位。
spacing = math.sqrt(math.pi)
offline = qec.gkp_decode([1.25 * spacing, -0.5 * spacing], spacing=spacing, gain=0.8)
print(offline.displacement / spacing)  # 约为 [-0.2, 0.4]
```

`gkp_decode` 按元素处理标量、单轴或多条读数，保持输入形状，不调用物理引擎，也不再次执行位移。
两种回放方式只选一种。`record.samples` 已经换算过，回放它时无需传源端单位。
`SteaneGKP` 的默认格距为 $L=\sqrt{\pi}$。若沿用旧光路的自定义标定值，将原生格距除以
$u=\sqrt{\hbar_{\rm src}/2}/\kappa_{\rm src}$ 后传入 `spacing`。反馈增益、分支权重和损耗透射率不变。

| 量 | 默认光路单位 | QEC 单位 |
|---|---|---|
| 真空协方差 | $I$ | $I/2$ |
| 方格码逻辑格距 | $\sqrt{2\pi}$ | $\sqrt{\pi}$ |
| 读数 | `raw_samples` | `samples`，原始值除以 $\sqrt{2}$ |
| 位移 | `native_displacement`，QEC 位移乘以 $\sqrt{2}$ | `displacement` |

## 独立 QEC 进程

若整个进程只运行标准单位的 QEC 实验，可在创建任何态和光路之前调用以下设置，再从头执行上面的示例。
此时 $u=1$，两个接口使用相同的数值。

```python
import deepquantum.photonic as dqp

dqp.set_hbar(1)
dqp.set_kappa(2**-0.5)
```

这两个设置会影响整个进程。导入 `qec`、调用 `SteaneGKP` 或离线译码均不会自动切换单位。
从制备到最后一次物理读出都要保持同一套单位。原生态和手工重组的张量可能没有制备时的标定。
QEC 在首次接收这类输入时按当前光路单位解读，不能从数值反推出制备单位。
需要保留完整读出参考时，可在每段光路执行后使用[资源态与表示转换](gkp_resources_cn.md)中的 `qec.circuit_output`。

## 如何衔接后续分析

本例由 `QumodeCircuit` 负责物理演化和测量，`SteaneGKP` 与 `gkp_decode` 完成一轮内层纠错。
后续可结合 `GKPRecord` 中的连续读数和标定噪声模型，计算指定错误的条件概率或权重。
接入外码时，需要单独获取外码校验结果，再结合码结构和这些权重预测逻辑翻转，并与参考结果比较以估计逻辑错误率。
单轮的 q、p 读数本身无法提供外码校验结果。
