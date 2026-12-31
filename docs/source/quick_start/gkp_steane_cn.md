# 方格 GKP 的单轮 Steane 纠错

## 核心接口

- `SteaneGKP` 接收一个已制备的 Bosonic 或 Bargmann 联合态，依次测量并校正 q 和 p，返回剩余模式的条件态和纠错记录。
- 本页使用 Bosonic 后端。Bargmann 用法、指定读数回放和软信息见[两轮 GKP 纠错](gkp_bargmann_cn.md)。
- `gkp_decode` 从给定的读数、格距和增益计算综合征与建议位移，可用于离线回放。
- `DecodeResult` 保存读数 `samples`、综合征 `syndrome`、位移 `displacement`、格距 `spacing`、增益 `gain` 和反馈执行标记 `feedback_applied`。

## 单轮纠错

纠错器沿用 `photonic` 的 `hbar` 和 `kappa`，按当前设置计算默认格距 $L=\sqrt{\pi\hbar/2}/\kappa$。
本例在制备前选择 $\hbar=1$、$\kappa=1/\sqrt{2}$，对应 $L=\sqrt{\pi}$。
沿用光路默认值 $\hbar=2$、$\kappa=1/\sqrt{2}$ 时，可省略下面两行单位设置，此时 $L=\sqrt{2\pi}$。
从制备到最后一次光学读出，请保持单位一致。
自定义 `spacing` 时请使用与读数相同的单位。

数据模 0 经历透射率为 0.8 的损耗，辅助模 1 和 2 分别制备为逻辑加态和逻辑零态。
示例参数用于演示接口，不能据此推断逻辑错误率会降低。

```python
import math

import torch

import deepquantum as dq
import deepquantum.photonic as dqp
from deepquantum.photonic import qec

# 可选，在制备前选择光路单位
dqp.set_hbar(1)
dqp.set_kappa(2**-0.5)

torch.manual_seed(27)
cir = dq.QumodeCircuit(3, 'vac', backend='bosonic')
params = dict(phi=0.0, epsilon=0.32, amp_cutoff=0.005)
cir.gkp(0, theta=0.0, **params)
cir.gkp(1, theta=math.pi / 2, **params)
cir.gkp(2, theta=0.0, **params)
cir.loss_t(0, 0.8)

ec = qec.SteaneGKP(data_wire=0, q_ancilla_wire=1, p_ancilla_wire=2)
state, record = ec(cir())

assert math.isclose(record.spacing, math.sqrt(math.pi * dqp.hbar / 2) / dqp.kappa)
assert record.feedback_applied
print(record.samples, record.syndrome, record.displacement)  # 各按 (q, p) 排列
```

每次调用只处理一个联合态，三个模式编号从 0 开始且互不相同。
直接传入 `[cov, mean, weight]` 时，输出态使用默认 `cutoff`。
如需保留指定值，可改用 `ec(dqp.BosonicState(cir(), cutoff=cir.cutoff))`。
对条件态反向传播时，采样读数视为固定值，所得梯度未计入采样概率的变化。

## 输出态接续

返回的 `BosonicState` 已施加两次理想反馈，请勿重复施加记录中的位移。
移除两个辅助模后，数据模与参考模保留原相对顺序和条件关联。

```python
tail = dq.QumodeCircuit(1, state)
tail.ps(0, state.cov.new_tensor(0.2))
cov, mean, weight = tail()
assert cov.shape[-2:] == (2, 2)
```

本例三模联合态含 $37^3=50\,653$ 个高斯分量，增加模式时请留意分量数的乘积。
纠错器只能检查同一实例见过的协方差张量，无法从新张量还原制备单位。

## 离线解码

`gkp_decode` 将每个读数折回 $[-L/2,L/2)$，得到综合征 $r$ 和建议位移 $-\mathrm{gain}\,r$。
读数恰好位于半格时，综合征取 $-L/2$。
回放只使用保存的读数快照、格距和增益，之后改变全局单位不会影响结果。
如果将读数导出为列表，请一并保存原始 `dtype`，回放时按原精度恢复张量，避免半格附近的判决翻转。

```python
replay = qec.gkp_decode(record.samples, spacing=record.spacing, gain=record.gain)
assert not replay.feedback_applied
torch.testing.assert_close(replay.displacement, record.displacement)

# 从列表恢复时使用导出时记录的精度
readings, dtype = record.samples.tolist(), record.samples.dtype
restored = torch.tensor(readings, dtype=dtype)
offline = qec.gkp_decode(restored, record.spacing, record.gain)
torch.testing.assert_close(offline.displacement, record.displacement)
```
