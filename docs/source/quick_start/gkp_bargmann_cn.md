# 用 Bargmann 条件态接续两轮 GKP 纠错

`SteaneGKP` 和 `KnillGKP` 每次处理一个联合态，返回剩余模式的条件态和本轮记录。
可以传入已有联合态 `ec(joint)`，也可以传入制备电路 `ec(cir)`，每次调用都会重新执行该电路。
输出态保留输入的表示方式和未测模式的相对顺序。

## Knill 纠错与条件态续接

下面先制备数据模，再在每轮施加透射率为 0.96 的损耗并制备一对新的 Bell 辅助模。
`set_init_state(..., wires=0)` 将单模 Bargmann 态注册在底态的真空端口上，保留其他源和门。
Knill 测量原来的 0、1 号模，原来的 2 号模成为输出的 0 号模。
默认 `recovery='frame'` 将待处理的 X、Z 比特保存在 `frame_delta`。
这里用 `'active'` 在每轮内完成恢复，下一轮直接接收条件态。

```python
import torch

import deepquantum as dq
from deepquantum.photonic import qec

torch.set_default_dtype(torch.float64)
torch.manual_seed(204)
prep = dq.QumodeCircuit(1, 'vac', backend='bargmann')
prep.gkp(0, label='0', epsilon=0.54, env_cutoff=0.1)
initial = prep()

cir = dq.QumodeCircuit(3, 'vac', backend='bargmann', den_mat=True)
cir.loss_t(0, 0.96)
cir.gkp_bell([1, 2], epsilon=0.54, env_cutoff=0.06)

decoder = qec.GaussianShiftDecoder(sigma=(0.35, 0.40))
ec = qec.KnillGKP(0, 1, 2, recovery='active', decoder=decoder)
with torch.no_grad():
    cir.set_init_state(initial, wires=0)
    first, rec1 = ec(cir)
    cir.set_init_state(first, wires=0)
    second, rec2 = ec(cir)

    # 保持第二轮输入不变，指定相同的光学读数
    replayed, replay_rec = ec(cir, samples=rec2.samples)

decision = ec.decode(rec2.samples)
torch.testing.assert_close(replay_rec.llr, rec2.llr)
torch.testing.assert_close(decision.p_error, rec2.p_error)
print(decision.parity, decision.llr)
```

条件态已经归一化。若数据模来自有成功概率的制备过程，只在初始制备时计入一次该概率。
有限能量态的展开项数会随辅助模和轮次增长，示例中的截断和噪声宽度仅用于演示。

## 读数回放与离线判决

- `ec(cir, samples=...)` 对同一个输入执行条件测量和本轮反馈。回放时使用测量精度，保存读数时请保留原始张量精度。
- `ec.decode(rec.samples)` 仅做经典判决。即使配置了主动恢复，离线 Knill 记录仍将两位副产物标为待处理。
- `rec.samples` 是按 $(x,p)$ 排列的光学读数。平衡 Knill 协议内部乘一次 $\sqrt{2}$，得到 `rec.scaled_samples`。
- `qec.gkp_decode` 直接接收格点坐标下的读数。单独处理 Knill 记录时传入 `rec.scaled_samples`，不要再缩放。

默认 `decoder='nearest'` 只判决最近格点，无需噪声参数，`p_error` 和 `llr` 均为 `None`。
`GaussianShiftDecoder` 保留同一格点判决，按照 [Noh 和 Chamberland 式 (11)](https://arxiv.org/pdf/1908.03579#page=4) 计算给定残差时的奇偶判错概率 $p$ 和对数似然比 $\log((1-p)/p)$。
`sigma` 是格点坐标下取模前的高斯位移标准差，可传标量或按两轴传入一对数值。

```python
hard = qec.gkp_decode([0.10, 0.49], spacing=1.0)
soft = qec.gkp_decode(hard.samples, spacing=1.0, decoder=qec.GaussianShiftDecoder(0.35))
assert hard.peak_index.tolist() == soft.peak_index.tolist() == [0, 0]
print(soft.p_error)  # 约为 [0.04365, 0.47963]
```

## Steane 纠错

Steane 使用逻辑加态和逻辑零态作为辅助模，先按位置读数执行位移反馈，再耦合并测量动量辅助模。
输出保留数据模，两次位移都已施加。

```python
steane = qec.SteaneGKP(0, 1, 2, decoder=decoder)
source = dq.QumodeCircuit(3, 'vac', backend='bargmann')
source.set_init_state(initial, wires=0)
source.gkp(1, label='+', epsilon=0.54, env_cutoff=0.06)
source.gkp(2, label='0', epsilon=0.54, env_cutoff=0.06)
out, rec = steane(source)
offline = steane.decode(rec.samples)
torch.testing.assert_close(offline.displacement, rec.displacement)
assert rec.feedback_applied and not offline.feedback_applied
```
