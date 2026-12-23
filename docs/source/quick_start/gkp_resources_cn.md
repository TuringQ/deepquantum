# GKP 资源态与表示转换

`GKPResource` 保存单模资源、制备概率和来源信息。
理想态使用解析跟踪器，有限能量态可直接作为 `BargmannState` 或 `BosonicState` 交给 `QumodeCircuit`。

## 选择输入态

以下示例在独立进程中显式设置真空方差为 1/2 的正交量单位，须在创建态和光路前完成。
在已有的默认光路中使用 QEC 时可保留原生单位，见[单轮 Steane 纠错](gkp_steane_cn.md)。
从 `deepquantum.photonic.qec` 导入资源类。父包不再直接导出 `GKPResource`。
导入 QEC 不会替换 DeepQuantum 原生方法或修改全局单位。
QEC 生成的有限能量态是 `qec.QECBargmannState` 或 `qec.QECBosonicState`，分别继承对应的原生态，支持直接输入原生光路。

```python
import math
import torch
import deepquantum.photonic as dqp
from deepquantum.photonic import qec
from deepquantum.photonic.qec import GKPResource

dqp.set_hbar(1)
dqp.set_kappa(2**-0.5)

ideal = GKPResource('+i')
ideal.state.displace(0.12, -0.04)
ideal.state.update_frame(1, 0)
print(ideal.state.sample_modular('q', shots=4))

resource = GKPResource('+i', squeezing_db=10, orthonormalize=True)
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
需要模拟纯损耗等物理过程时，在制备阶段显式指定正则化，例如 `GKPResource('0', epsilon_reg=0.1)`。
正则化参数保存在 `metadata['epsilon']`，已经跟踪过的位移和帧不会自动复制到新资源。

有限能量态满足 $\tanh\epsilon=10^{-S/10}$，其中 $S$ 为名义压缩度（dB）。
`amp_cutoff` 控制梳齿包络截断，`cutoff` 控制默认的 Fock 读出维数。
制备使用双精度。QEC 生成的有限能量 Bargmann 态和引用该态的光路都会在危险的降精度操作前报错。
超过双精度可表示范围时会告警，单模资源的 `metadata` 提供 `precision_limited` 与 `components`。
改变截断条件后应复核能量、稳定子和读出收敛。

## 选择后端与精度

省略 `backend`、`target_accuracy` 并使用默认任务时，保留 M1 的返回类型，外部 Bosonic 态仍会转换成 Bargmann 密度核。
使用 `backend='auto'` 可保留原生输入，单次制备按后续任务、精度与预算选路，不移动已有资源到另一设备。
也可显式指定 `'bosonic'` 或 `'bargmann'`。指定的路径不可用时会报错。

| 任务 | 自动选择的起点 |
|---|---|
| `task='state'` | 新制备的态优先使用紧凑的 Bargmann Ket。外部输入保持原表示 |
| `task='gaussian'` | 新制备的态优先使用高斯和，便于执行连续高斯门和损耗。已有 Bargmann 核保留原表示 |
| `task='characteristic'` | 以联合特征函数为主要任务时，优先尝试可批量读出的 Bosonic 高斯和。若超出预算则尝试紧凑的 Bargmann 表示 |
| `task='fock'` | 使用 Bargmann，外部高斯和在入口转换一次。混态保留密度核 |

```python
native = GKPResource(
    '+i', squeezing_db=10, backend='auto', task='gaussian',
    target_accuracy=1e-7, max_memory='8GiB',
)
print(native.backend, native.metadata['estimated_error'])
lossy = dqp.QumodeCircuit(1, native.for_circuit(loss=True))
lossy.loss_t(0, 0.92)
lossy.to(torch.double)
lossy()
print(lossy.photon_number_mean_var())
```

`for_circuit(loss=True)` 仅在传入有损光路前把 Bargmann Ket 提升为密度核，不改变原态。
给光路设置 `den_mat=True` 无法替代这一步，光路会根据原生输入确定表示。
单个 `loss_t(0, encode=True)` 的透射率为零时，`gkp_quality` 和 `GKPProduct` 会保留计算单边导数所需的场信息。
对两种后端，建议在每段光路执行后、再次运行该光路之前调用 `qec.circuit_output(circuit)`。
它读取本次执行的原始计算图并合并前序损耗信息，同时保留参考频率、单位、截断和内存预算。
调用 `circuit(state=resource.state)` 时，QEC 制备的态会自动传递格点标定。
若自定义标定仅保存在原生输入对象上，先执行 `circuit(state=native)`，再调用
`qec.circuit_output(circuit, input_state=native)`。对 Bosonic 光路需传入本次实际使用的对象。
若原始输入为没有标定的张量，或需要另选参考格点，可用 `source=resource` 显式指定读出参考。
两个参数可以同时使用，显式参考不能放宽输入态的内存或单位限制。
复制或重新拼装张量可能丢失来源信息，长期保存时应一并记录单位与标定。
单独使用 `dqp.BosonicState(output)` 重建三个张量无法恢复这些信息，尤其可能丢失零透射率处的梯度。
对含有线性场响应的观测量，功率导数可能发散。例如，完全损耗时相干态特征函数的虚部可有无穷大的斜率。
Bosonic 态依赖制备时的正交量单位，使用过程中应保持相同单位。

若两条独立光路共享同一透射率 $T=\cos^2(\theta/2)$，在完全损耗处应将同一个耦合角传给两条光路的 `loss`。
这样保留了场振幅的符号。对最终标量调用 `dqp.transmittance_grad`，可以计入分别对两个 `loss_t` 求导时遗漏的交叉项。
下面计算两个位移 GKP 态的 $\operatorname{Re}\langle e^{i(q_1+q_2)}\rangle$ 在 $T=0$ 处的右导数。

```python
def attenuated_grid(angle):
    source = GKPResource('0', squeezing_db=8, backend='bargmann')
    circuit = dqp.QumodeCircuit(1, source.for_circuit(loss=True))
    circuit.d(0, 0.5, 0.0)
    circuit.loss(0, encode=True)
    circuit.double()(angle)
    return qec.circuit_output(circuit)


angle = torch.tensor([math.pi], dtype=torch.double, requires_grad=True)
grids = qec.GKPProduct(attenuated_grid(angle), attenuated_grid(angle))
signal = grids.characteristic([1.0, 1.0, 0.0, 0.0]).real.sum()
print(dqp.transmittance_grad(signal, angle).item())  # 约 -1.95988
```

经过光路后，输出态可能已失去原来的晶格标定。`gkp_quality` 对没有标定的输入默认使用方格量子比特的频率。
例如，沿原坐标比较 qunaught 在相移前后的对比度时，可用下列接口保留输入频率，或对裸输出显式指定 `frequencies=source.metadata['frequencies']`。
若光路包含旋转或压缩，沿原坐标的对比度和沿变换后晶格的对比度可以不同。

```python
source = GKPResource('qunaught', squeezing_db=10)
optics = dqp.QumodeCircuit(1, source.for_circuit())
optics.ps(0, 0.0)
optics.double()()
output = qec.circuit_output(optics)
measured = qec.gkp_quality(output)
torch.testing.assert_close(measured['stabilizers'], source.quality()['stabilizers'])
```

`target_accuracy` 比较两轴复稳定子、光子数均值和方差与更细位置梳齿参考值之间的最大绝对差。
有精度目标时，初始阈值取 `amp_cutoff` 与 `1e-4` 中较小者，逐次收紧。
Bosonic 路径按波函数幅度阈值的平方截断 Wigner 包络。
自动选择允许在当前表示无法满足目标时改用另一种可行表示。
即使省略 `target_accuracy`，显式设置 `backend='auto'` 且 `task='state'` 时，如果 Bargmann 真空系数的双精度范围装不下所请求的梳齿，也会尝试 Bosonic 表示。
省略后端的兼容路径、显式指定 Bargmann 和 Fock 任务仍保留原生核，此时应检查精度告警和 `precision_limited`。
`metadata` 记录最终阈值、分量数、估算偏差及发生切换时的 `fallback`。
这是源端数值收敛检查，不保证后续演化误差或逻辑错误率。

## 批量制备与保存

```python
probes = GKPResource.batch(
    ['0', '1', '+', '-', '+i', '-i'],
    squeezing_db=10, orthonormalize=True, backend='auto',
)
print(probes.quality()['stabilizers'].shape)  # (6, 2)
print(probes.estimate_dm_bytes())  # 直接估算，不展开密度核

grid = GKPResource('qunaught', squeezing_db=10)
saved = grid.state_dict()
restored = GKPResource('qunaught', squeezing_db=10)
restored.load_state_dict(saved)
torch.testing.assert_close(grid.quality(), restored.quality())
```

一个批次共享晶格、截断和正交化，支持逻辑标签和 Bloch 角。
扫描角度时可以直接传入形状为 `(batch, 2)` 的实浮点张量，每行依次为弧度制 `theta`、`phi`，无需逐个拆成 Python 元组。
角度张量和压缩度张量应在同一设备上，两个有限能量后端均支持反向传播。

```python
angles = torch.tensor([[0.3, -0.4], [1.2, 0.7]], dtype=torch.double, requires_grad=True)
scan = GKPResource.batch(angles, squeezing_db=10, backend='auto', orthonormalize=True)
energy = scan.quality()['photon_mean']
grad, = torch.autograd.grad(energy.mean(), angles)
print(energy.shape, grad.shape)  # (2, 1), (2, 2)
```

可训练参数在每次前向时重新制备，固定格点和常量算符可复用。
选择截断与后端是离散决策，梯度只对应当前选择和固定支持集。

保存资源包装器的 `state_dict()` 可保留晶格频率、标称参数、制备概率、事件和转换记录。
恢复时使用形状与表示一致的资源。旧检查点缺少这些信息，加载时会告警并使用接收对象的元数据。
重新包装同一个 qunaught 原生对象时会保留诊断频率。仅保存 `resource.state.state_dict()` 会丢失制备记录，跨晶格恢复时需要显式指定 `frequencies`。
QEC 子类会在 PyTorch 的检查点元数据中保留精度保护、参考频率和内存预算。
请使用对应的 QEC 子类或资源包装器接收检查点。普通原生态的加载与精度转换沿用上游行为。
用 `torch.save(module.state_dict(), path)` 保存完整对象。旧版裸态检查点或转换成普通 `dict` 的副本可能缺少标记，建议按源精度恢复。
恢复有限能量 Bargmann 资源时，如果接收对象的精度会使梳齿系数下溢，加载会报错。可先将接收对象转为 `torch.double`。
恢复 Bosonic 资源时，若均值或权重含非零虚部，请使用复数接收缓冲区。若制备概率极小，请使用足以保留该概率的精度。
从 Bargmann 转换到 Bosonic 后，极小的干涉权重仍可能决定高次谐波的幅度。
若 `.float()`、`.to(torch.float32)` 或默认加载检查点会使非零权重分量落到目标类型的最小正规数以下，或使正制备概率变成零，资源和组合会在修改前报错。
此时请保留双精度。默认加载也会拒绝丢弃虚部的写入。若希望沿用检查点张量的精度和设备，可使用 `load_state_dict(saved, assign=True)`。
检查点恢复的是固定的光学状态。若接收对象由可训练参数计算得到，加载会解除原计算图的关联，避免错误沿用旧参数的梯度。
继续训练时，保存并恢复压缩度、逻辑角度等可训练参数及优化器状态，然后在前向计算中重新制备资源。

## 组合资源与转换表示

对单模 Fock 张量构造的 `BargmannState`，`gkp_quality` 和 `GKPProduct.characteristic` 按输入张量的实际维数计算位移期望。
原始 Ket 可以直接收缩，无需构造密度矩阵。改变默认读出参数 `cutoff` 不会截短已输入的系数。
对 `qec.QECBargmannState` 构造的未演化单模 Fock 纯态，`norm()` 和 `photon_number_mean_var()` 直接从占据概率计算，后者会先归一化。
构造状态时可能会裁掉输入末尾的零，因此相同的 `cutoff` 不保证检查点形状相同。
`GKPResource` 和 `GKPProduct` 可恢复完整的单模 Fock 检查点，包括旧版补零输入。接收端请使用同类型、同批次且原始维度足够的 Fock 张量。
例如要恢复旧版补零至 8 维的单光子态，请用 `qec.QECBargmannState(data, nmode=1)` 接收长度为 8 的张量。普通原生态在裁剪尾零后无法推断原始维度。
比较同一个态的两种读出时，请先归一化输入，并让 `characteristic` 的方向和频率与稳定子一致。

```python
bell_bs = qec.gkp_bell(10)
bell_sum = qec.gkp_bell((10, 12), method='controlled')
print(bell_bs.norm(), bell_sum.norm())
mean, variance = bell_bs.photon_number_mean_var()
print(mean.shape, variance.shape)  # (1, 2), (1, 2)

source = dqp.GKPState(theta=0.7, phi=0.2, epsilon=0.1).to(torch.double)
density = qec.bosonic_to_bargmann(source)
restored = qec.bargmann_to_bosonic(density)
print(density.norm(), restored.weight.sum(-1))
```

默认 Bell 制备使用两份 qunaught 和平衡分束器。
受控路线对第一份逻辑零态做 Fourier 变换，再以分束器和压缩门实现单位增益 SUM。
两条路线在有限能量下的包络一般不同。
截断后的积态用两个单模重叠矩阵重新归一化。相同输入参数可复用，传入一对参数时分别保留梯度。
对刚制备的单模 Bargmann 梳状 Ket 和双精度 Bell Ket，`norm()`、`photon_number_mean_var()` 和 `quadrature_mean()` 可直接计算，无需先构造密度核。
其中 `quadrature_mean(normalize=False)` 保留态权重，同样可以直接计算。
原生 Bell 态保留联合截断掩码，默认的 `photon_number_moments()` 返回两模光子数协方差与均值。
当两臂各有约 $n$ 个输入梳齿时，利用输入重叠矩阵可将完整分量对的 $O(n^4)$ 读出降到 $O(n^3)$。
无显式内存限制时，CUDA 上的范数和单臂光子数仍使用实测更快的分块积分。改变系数、替换内核或继续施加光学门后会重新选择适用路径。

```python
data_state = GKPResource('+i', squeezing_db=10, max_memory='1GiB').state
joint = data_state.tensor_product(bell_bs)
print(joint.estimate_dm_bytes())  # 2266426800，超过 1 GiB
```

以上例子只构造三模 Ket。在此预算下 `joint.to_dm()` 会在展开前报错。
即使联合 Ket 能用双精度表示，构造密度核时仍可能出现系数下溢。例如两份 15 dB 的逻辑零态相乘后，`to_dm()` 会拒绝这样的展开。
只需读取独立源的观测量时，可直接使用下文的 `GKPProduct`。
`max_memory` 可使用字节数或带单位的字符串，例如 `'8GB'` 与 `'8GiB'`。
在 QEC 入口组合、拼接或转换时，沿用各输入和本次调用中最小的显式预算。
与普通原生态组合时可使用 `qec.GKPProduct(...).to_bargmann()`。若左操作数为普通原生态，直接使用其 `tensor_product` 不会执行 QEC 预算检查。
从资源检查点恢复时，保留检查点与接收资源中更严格的预算。
已有的 Bargmann 密度核转为 Bosonic 时，新分配的实协方差矩阵、复均值和复权重也计入输出预算。
可用 `qec.bargmann_to_bosonic(rho, max_memory='1GiB')` 为本次转换设置额外上限。
估算针对稠密结果张量，不包含临时工作区、缓存或自动微分保存的中间量。
未指定预算时，带精度保护的 CUDA 梳齿仍会拒绝超过设备总显存的密度展开。

`resource.to_dm('photon_loss')` 返回密度核，保留原态，并将提升原因与分量数写入 `resource.conversions`。
双向转换保留有限高斯和的复均值、复权重及相干交叉项。
若存在辅助求导变量、复协方差或普通浮点权重无法表示的远端干涉项，转换将报错，调用方可继续使用原表示。
从 Bosonic 转换到 Bargmann 时还会检查迹因子的数值范围。反向求导时，光子数方差所需的四阶矩会进一步放大梯度。
例如，15 dB 的 `qunaught` 在 `amp_cutoff=1e-5` 时能进行无梯度转换，但对压缩度求导时会触发保护。
此时可直接在原 Bosonic 资源上调用 `quality()`，保留压缩度梯度。

### 高压缩 Bell 资源的因子化读出

强压缩时，远端梳齿在位置空间仍有可观的概率，Bargmann 真空系数却可能已经下溢。
即使裁剪后重新归一化得到 1，光子数均值和方差仍可能偏离目标。
只需源端观测量时，可用 `factorized=True` 直接保存两份输入梳状波包及制备光路。两个输入相互独立，两个输出模仍然保留纠缠。

```python
level = torch.tensor(30.0, dtype=torch.double, requires_grad=True)
pair = qec.gkp_bell(level, factorized=True, target_accuracy=1e-7)
cov_n, mean_n = pair.photon_number_moments()
print(pair.input_components, pair.amp_cutoff, pair.estimated_error)
print(mean_n)  # 双 qunaught，每臂约 499.5 个光子
print(torch.autograd.grad(mean_n.sum(), level)[0])
```

对输入索引 $i,j$，令 $s=i+j$、$d=i-j$。若单臂保留 $-r$ 到 $r$ 的梳齿，则 $s,d$ 同奇偶，且 $|s|+|d|\leq 2r$。
格距为 $a$、$t=\tanh\epsilon$ 时，包络与重叠的乘积为 $\exp[-a^2(ts^2+d^2/t)/4]$。
按奇偶性累积前缀和，可在线性时间和空间内计算归一化、两模正交量矩、光子数均值与协方差，以及单个频率向量的特征函数。计算包含所选有限支撑内的交叉项。
两种制备路线和不等压缩度均适用，例如 `gkp_bell((15, 20), method='controlled', factorized=True)`。

Bell 的 `target_accuracy` 对照更细的输入梳齿，检查规范单位下的输入正交量方差、输出光子数均值和协方差的最大绝对差。离散支撑确定后保留梯度。
如果要求严于双精度参考分辨率，会明确报错。仍可显式设置 `amp_cutoff` 做收敛对照。
因子化表示用于资源分析。需要接入 `QumodeCircuit` 时，使用 `pair.to_bargmann()`。如果转换会再次裁剪支撑或超过内存预算，转换会中止。

### 多模独立资源

```python
data = GKPResource('+i', squeezing_db=30, backend='auto', target_accuracy=1e-7)
pair = qec.gkp_bell(30, factorized=True, target_accuracy=1e-7)
register = qec.GKPProduct(data, pair, max_memory='1GiB')
print(register.estimate_dm_bytes())  # 只估算等价密度核，不分配
print(register.photon_number_mean_var()[0].shape)  # (1, 3)
print(register.quadrature_moments([2, 0])[0].shape)  # (1, 4, 4)
k_bell = math.sqrt(math.pi)
print(register.characteristic([0, k_bell, -k_bell, 0, 0, 0]))  # Bell 两臂 q 差，约 0.9984
print(register.characteristic([0, 0, 0, 0, k_bell, k_bell]))  # Bell 两臂 p 和，约 0.9984
```

因子之间的协方差为零。每个因子内部的关联保留，批次大小为 1 的因子可以广播。
同一个因子化 Bell 态、Bargmann 网格、原始 Fock 输入或 Bosonic 资源对象可表示多份共享参数、相互独立的制备。读出时将这些副本的频率合并成批次计算，每份频率的梯度独立保留。
保存 `GKPProduct.state_dict()` 时，组合会额外记录原生 Bargmann 因子的晶格频率、截断、精度保护和内存限制。
恢复时保持因子的顺序和表示一致。若将两份不同的制备载入同一个共享对象，加载会在复制前报错。独立制备应分别构造接收对象。
若不同因子的接收张量是重叠视图，默认加载会先为它们分配独立缓冲区，避免后写入的因子覆盖先前的结果。
`state_dict()` 返回浅拷贝。若源端和接收端复用了相同对象，交换因子顺序前请先用 `torch.save` 和 `torch.load(..., weights_only=True)` 取得独立快照。
保存并加载因子化 Bell 态后可重建梳齿范围。直接加载原生 Bell 核会使依赖制备信息的快速读出失效，需重新评估内存预算。
若用 `strict=False` 只加载因子化 Bell 态的 `width`，将按接收端的制备方法与 `amp_cutoff` 重建梳齿，原精度目标与误差估计失效。需要复现原制备条件时请同时保留 `_extra_state`。
上例的模式顺序是数据模、Bell 第一臂、Bell 第二臂。`characteristic` 采用真空方差为 1/2 的规范单位，频率顺序为所有 q 后接所有 p，每个批次返回一个复数。
任意演化后的外部态可能需要本因子的局部密度核。
只有需要跨因子施加光学门时才调用 `register.to_bargmann()`，传入 `den_mat=True` 可请求密度核。存在混态时会自动提升。
全为纯态时，默认按联合 Ket 的系数范围检查。两份 15 dB 逻辑零态可以导出联合 Ket 并读出 Fock 幅度。
若后续 `to_dm()`、`norm()` 或光子数矩计算需要展开密度核，仍会检查下溢和内存限制。独立因子的观测量可直接从 `register` 读取。
组合默认限制联合核为 1 GiB，显式传入 `max_memory=None` 可仅保留各因子原有的限制。
因子化优势适用于耦合前的独立资源，不能在耦合后继续假定这些因子相互独立。

### 检查对称 Bell 态的 Schmidt 秩

```python
tight = qec.gkp_bell(30, factorized=True, amp_cutoff=1e-9)
spec = tight.schmidt(tail_tolerance=1e-9, max_rank=2)
print(spec['rank'], spec['tail_weight'])  # 2，丢弃权重约 1.24e-19
```

这项可选分析仅适用于等阻尼双 qunaught 和平衡分束器。输出梳齿重叠，因此先用物理 Gram 矩阵正交化，再利用正负格点及交换对称性求解。
`left` 和 `right` 的列为局部归一化位置波包基中的系数，`singular_values` 保留截断前的归一化尺度。
有限输入方形支撑变换后形成菱形，所需秩依赖截断和尾重目标。秩上限不足会报错，原因子化资源保持不变。
该分析需要稠密矩阵和三次时间，不参与常规读出，也不对离散选秩或简并向量求导。

## 接入预示态

```python
source = dqp.QumodeCircuit(2, 'vac', backend='bargmann')
source.s2([0, 1], 0.3)
source.to(torch.double)
source()
conditional, p = source.post_select(0, 1, detector='pnrd')
heralded = GKPResource(conditional, probability=p, event=(1,))
print(heralded.probability, heralded.quality()['photon_mean'])
```

本例的输出是单光子态，用于检查预示事件接口。
`detector='threshold'` 返回密度算符。接口验证模式与归一化，不根据名义 dB 自动认定一种资源适合纠错。
`quality()` 按 q、p 顺序报告稳定子期望、等效峰宽、有效压缩度，并提供光子数均值和方差。峰宽由稳定子模长折算。
评估预示态时可以用 `heralded.quality()['stabilizers'].abs().amin(dim=-1)` 记录两轴中较弱的对比度。
如需筛选，应使用为目标协议标定的阈值，分别记录制备概率和纠错后读数的接受率。

## 离线核对公开层析数据

导入层析数据时，事件编号和整数 `sample_count` 会转为 Python 整数，便于通过 `weights_only=True` 恢复检查点。自定义元数据也建议使用 Python 基本类型或张量。

从 [Xanadu 数据仓库](https://github.com/XanaduAI/xanadu-gkp-data/tree/5a49ea80a3d3776042474a154e335246291ece8c) 取出 `analysis_results.npy`，保存在当前目录即可离线复算。
所用文件的 SHA-256 为 `f8e4f8262310b4339dbc2d5a5eb850d733e122a12c6105c8c29033bb10f9e1a0`。
[实验论文图 3](https://www.nature.com/articles/s41586-025-09044-5) 中的 (3,3,3) 事件对应矩形格，重构已含截至零差探测端的损耗。

```python
import numpy as np

data = np.load('analysis_results.npy', allow_pickle=False)
event = (3, 3, 3)
record = qec.import_tomography(
    data[event], events=[event], source='Xanadu 5a49ea8',
    reference_plane='homodyne', lattice='rectangular',
)
alpha = 1.86
frequencies = (2 * math.pi / alpha, alpha)
quality = qec.gkp_quality(record.state, frequencies=frequencies)
print(quality['stabilizers'].abs())  # [[0.2409, 0.2728]]
print(quality['squeezing_db'])       # [[0.4283, 0.8250]]
print(quality['photon_mean'])        # [[5.2299]]
```

可以从原始 Fock 矩阵独立计算两轴边缘分布，再积分核对复稳定子期望。
未演化的 Fock 密度核可直接收缩位移算符矩阵与光子数对角元。
固定频率的算符按维数、频率、精度和设备缓存。演化改变核的结构后会使用通用积分。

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
