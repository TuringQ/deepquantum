# 线路绘图

`QubitCircuit` 和 `QumodeCircuit` 的 `cir.draw()` 都默认返回 Matplotlib 的 `Figure`，并提供 PNG 预览。
在 Notebook 中，把 `cir.draw()` 放在单元格末尾即可查看线路。
插入飞书文档或演示文稿时，可用 `cir.draw(filename='circuit.png')` 保存图片。
需要更高分辨率时，使用 `cir.draw(filename='circuit.png', scale=2)`。

绘图直接读取线路上的操作和当前参数，不执行前向计算，也不会发起测量。
如果需要显示编码后的数值，先调用 `cir.encode(data)` 或运行带有输入数据的线路。

## 量子比特线路

```python
from math import pi

import deepquantum as dq

q = dq.QubitCircuit(4)
q.h(0)
q.ry(1, pi / 4)
q.cnot(0, 2)
q.rzz([1, 2], -pi / 3)
q.crx(2, 3, pi / 2)
q()
q.measure(shots=8, wires=[0, 3])
q.draw()
```

Rzz 的两个无编号小方框标出共同参与 ZZ 旋转的 q₁ 和 q₂。
交换这两个比特的顺序不影响操作，Rxx、Ryy、Rxy 和 iSWAP 也使用相同的标记。

RBS 和多比特自定义门用方框中的数字标出端口顺序。
例如，`q.rbs([3, 0], pi / 4)` 的 0 和 1 分别对应 q₃ 和 q₀。

实心圆表示量子控制位，带加号的圆表示受控 X 门的目标位。
控制线跨过其他比特时，中间横线的小缺口表示该比特不参与操作。

使用 `condition=True` 时，虚线上的小表盘标出提供测量条件的比特。
例如 `q.rzz([0, 3], -pi / 3, controls=[1, 2], condition=True)` 在 q₁ 和 q₂ 均为 1 时对 q₀ 和 q₃ 施加 Rzz。
线路末端带 Z 的表盘表示 `measure` 指定的计算基读出。

`draw` 不再通过 QASM 调用 Qiskit。
`q.qasm()` 仍可单独使用。
原先传给 Qiskit 的专用样式参数和 LaTeX 输出不再提供，`output='text'` 直接返回字符串。

## 光量子线路

```python
from math import pi

import deepquantum as dq

p = dq.QumodeCircuit(4, 'vac', backend='gaussian')
p.s(0, 0.5)
p.d(1, 0.4)
p.bs([0, 1], [pi / 4, 0])
p.ps(0, pi / 2)
p.mzi([3, 1], [pi / 3, pi / 6], phi_first=True)
p.loss_t(1, 0.9)
p.homodyne_x(0)
p.homodyne_p(1)
p.draw(filename='optical.png')
```

相邻模式的 BS 和 MZI 用弯曲波导接入浅色耦合区。
跨模式门和多端口门按传入的 `wires` 顺序标注局部端口号。
上例中 MZI 的端口 0 在模式 3，端口 1 在模式 1。
端口 0 上的短标记位于输入侧时为 MZI-PT，位于输出侧时为 MZI-TP。

橙色辐射箭头表示光子损耗，T 表示功率透过率。
末端带 φ 的表盘表示已注册的零差测量，φ 是测量相位。
上例中的 `homodyne_x` 和 `homodyne_p` 分别对应 φ = 0 和 φ = π/2。
图中只显示显式加入线路的操作，不展开硬件模型中的插件。

## 延时环和多步展开

```python
from math import pi

import deepquantum as dq
import deepquantum.photonic as dqp

p = dq.QumodeCircuit(2, 'vac', backend='gaussian')
p.s(0, 0.4)
p.bs([0, 1], [pi / 4, 0])
loss = dqp.PhotonLoss(0.8, convention='t')
p.delay(0, ntau=2, inputs=[pi / 6, pi / 3], loop_gates=[loss])
p.delay(1, ntau=3, inputs=[pi / 4, pi / 6], convention='mzi')
p.homodyne_x(0)
p.homodyne_p(1)
p.draw(filename='loop.png')
p.draw(unroll=True, filename='one-step.png')
print(p.tdm_output_wires(4))
p.draw(nstep=4, filename='four-steps.png')
p.draw(nstep=4, fold=-1, filename='all-wires.png')
```

物理光路中的 N 表示环的延时步数，环上的辐射箭头表示环内损耗。
`unroll=True` 展开一步，指定 `nstep` 会直接展开相应步数。
BS 环展开后包含一个固定 φ 的分束器和一个相移门，MZI 环则展开为 MZI-TP。

展开图中的 u 下标沿用 `global_circuit` 的模式编号，τ 表示相邻两拍的时间间隔。
左侧括号标出每个环的延时，上例的 2τ 环包含 u₀、u₁，3τ 环包含 u₃、u₄、u₅。
单步图按编号从上到下排列，每个环的周期只在左侧标注一次。

多步图在上方标出各拍时刻。
下表列出了四步展开时参与耦合的环内模式和 `tdm_output_wires(4)` 返回的空间输出编号。

| 时刻 | 2τ 环参与耦合的模式 | 3τ 环参与耦合的模式 | 当拍空间输出编号 |
| --- | --- | --- | --- |
| t | u₀ | u₃ | `[2, 6]` |
| t + τ | u₁ | u₄ | `[7, 8]` |
| t + 2τ | u₀ | u₅ | `[9, 10]` |
| t + 3τ | u₁ | u₃ | `[11, 12]` |

## 长线路与导出

在不改变各条线上操作顺序的前提下，绘图会把跨度互不重叠的门放在同一列。
`fold` 控制每行显示的绘图列数，默认根据列宽自动折行，`fold=-1` 保持单行。
多步展开过宽时，默认按时间步分图，从左到右、从上到下阅读。
各图中环内模式的位置固定，空间端口只显示当拍的全局编号，可对照 `tdm_output_wires(nstep)` 查看。
需要同时查看所有空间线时，用 `fold=-1` 按全局编号连续绘制，或指定正整数按列折行。

```python
fig = q.draw(filename='qubits.png', fold=12, show_params=False)
fig.savefig('qubits.pdf')
q.draw(filename='qubits.svg')
print(q.draw(output='text'))
```

`show_params='brief'` 默认省略 BS 的固定角度以及部分固定为零的次要相位。
`show_params=True` 或 `'all'` 显示所有标量参数，`False` 或 `'off'` 隐藏参数。
`scale` 调整新建图的尺寸。

省略 `output` 时，`filename` 的扩展名决定保存格式。
默认图使用 Matplotlib，可直接保存 PNG、PDF 等格式，文件名没有扩展名时会补上 `.png`。
传入 `ax` 可在已有的 Matplotlib 坐标轴上绘制。
未指定坐标轴时，`.svg` 和 `.txt` 会分别选择原生 SVG 和文本输出。

如果原来通过 `p.draw().tostring()` 获取光路的 SVG 源码，改用 `p.draw(output='svg').tostring()`。
两类线路均支持 `output='svg'` 返回 `svgwrite.Drawing`、`output='mpl'` 返回 `Figure` 和 `output='text'` 返回字符串。
