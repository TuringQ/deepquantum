# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: dq
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 光量子线路教程

# %%
import random

import deepquantum as dq
import deepquantum.photonic as dqp
import numpy as np
import torch

print('version', dq.__version__)

seed = 42

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# %% [markdown]
# ## 基于Fock后端构建光量子线路

# %% [markdown]
# ### Fock态
#
# 光量子线路Fock态（量子数态）可以表示为 $ \left |n_1,n_2,...,n_m\right \rangle$，其中 $ n_k $ 表示第 $k$ 模的光子数。
# 在DeepQuantum的Photonic模块中，Fock态用 ``FockState`` 表示。
#
# 我们利用 ``FockState`` 准备一个3模的量子态，其中第一、三模光子数为1，第二模为0：

# %%
qstate = dq.FockState(state=[1, 0, 1])
print(qstate)

# %% [markdown]
# 其数据为torch的tensor，存在属性 ``state`` 中：

# %%
print(qstate.state)

# %% [markdown]
# 输入态的类型也可以是 ``torch.Tensor`` ，并支持 ``batch`` 输入：

# %%
state = torch.tensor([1, 0, 1])
qstate = dq.FockState(state=state)
print(qstate)

batch_state = torch.randint(0, 2, (4, 3))
print(batch_state)
qstate = dq.FockState(state=batch_state)
print(qstate)

# %% [markdown]
# ``state`` 的输入也可以是真空态'vac'或全零态'zeros'，表示所有模式均无光子：

# %%
vacuum_state = dq.FockState(state='vac', nmode=3)
print(vacuum_state)

zeros_state = dq.FockState(state='zeros', nmode=3)
print(zeros_state)

# %% [markdown]
# 其中，可选输入参数 ``nmode`` 表示模式数。
# 当模式数小于 ``state`` 代表的模式数时，会根据 ``nmode`` 截断；当模式数更大时，会自动补0：

# %%
tc_state = torch.tensor([1, 0, 1, 0])
qstate = dq.FockState(state=tc_state, nmode=3)
print(qstate)

qstate = dq.FockState(state=tc_state, nmode=5)
print(qstate)

# %% [markdown]
# 最后一个可选参数 ``basis`` 默认为 ``True``，当输入为叠加态（如 $\frac{\sqrt{2}}{2}\left |1,0,1,0\right \rangle + \frac{\sqrt2}{2}\left |0,1,1,0\right \rangle $）时，需要设置为 ``False``。
# 此时Fock态由带batch的张量积表示，cutoff为总光子数和+1：

# %%
qstate = dq.FockState(state=[(np.sqrt(2) / 2, [1, 0, 1, 0]), (np.sqrt(2) / 2, [0, 1, 1, 0])], basis=False)
print(qstate)

# 得到batch形式的Fock state tensor
print(qstate.state.size())

# %% [markdown]
# 另外， ``FockState`` 支持根据字典序比较大小，从而实现对采样后的字典根据Fock态进行排序：

# %%
state_a = dq.FockState(state=[0, 0, 1])
state_a2 = dq.FockState(state=[0, 0, 1])
state_b = dq.FockState(state=[0, 0, 2])

print(state_a == state_a2)
print(state_a < state_b)

# 构建一个简单Qumode线路
cir = dq.QumodeCircuit(nmode=3, init_state=[1, 2, 0])
cir.bs(wires=[0, 1], inputs=[np.pi / 3, np.pi / 3])
cir.bs(wires=[1, 2], inputs=[np.pi / 3, np.pi / 3])
# 前向函数
cir()
# 采样测量
result_dict = cir.measure()
print('采样结果（默认按样本数由高到低排序）：', result_dict)

# 对采样结果按Fock态排序
sorted_dict = dict(sorted(result_dict.items(), key=lambda x: x[0], reverse=True))
print('采样结果（按样本态字典序排序）：', sorted_dict)

# %% [markdown]
# ### 构建光量子线路

# %% [markdown]
# #### 初始化
#
# 光量子线路对应着DeepQuantum Photonic模块的 ``QumodeCircuit`` 类。
# 仅需指定空间模式数 ``nmode`` 和初态 ``init_state``，即可完成初始化：

# %%
cir = dq.QumodeCircuit(nmode=3, init_state=[1, 0, 1])

# %% [markdown]
# 类似 ``FockState`` ，``init_state`` 也支持输入为torch.tensor。
# 输入还支持使用 ``FockState``：

# %%
cir1 = dq.QumodeCircuit(nmode=3, init_state=torch.tensor([1, 0, 1]))

fockstate = dq.FockState(state=[1, 0, 1])
cir2 = dq.QumodeCircuit(nmode=3, init_state=fockstate)

# %% [markdown]
# 当量子态空间较大时，可以在初始化时，设定光子截断数 ``cutoff`` 来降低计算复杂度，表示每模的光子数上限+1。
# 默认值为总光子数+1。

# %%
# 无cutoff时
cir = dq.QumodeCircuit(nmode=3, init_state=[2, 1, 0])
print('默认cutff时,末态概率分布为:\n', cir(is_prob=True))

# 设定cutoff为3，即每模不超过2光子
cir = dq.QumodeCircuit(nmode=3, init_state=[2, 1, 0], cutoff=3)
print('cutff=3时,末态概率分布为:\n', cir(is_prob=True))

# %% [markdown]
# #### 量子门
#
# 初始化后，可以加入各种光量子门
#
# 当前模拟器支持加入下列门：
#

# %% [markdown]
# - ``ps``：移相器，对应的酉算符表示如下，
# $${PS}(\theta) = \exp(i \theta \hat{a}^\dagger \hat{a})$$
# 作用在生成算符 $\hat{a}^\dagger$ 上的酉变换矩阵如下，
# $${PS}(\theta)\hat{a}^\dagger{PS}^\dagger(\theta) = U^T(\theta)\hat{a}^\dagger$$
# $$U(\theta) = e^{i\theta}$$
#
# ``ps`` 中， ``wires`` 参数表示作用的空间mode（数据类型为 ``int`` ）, ``inputs`` 输入移相器对应的相位角 $\theta$
#

# %% [markdown]
# - ``bs``：可调分束器, 对应的酉算符表示如下
# $$BS(\theta, \phi) = \exp[\theta(e^{i\phi }\hat{a}_1\hat{a}_2^\dagger-e^{-i\phi}\hat{a}_1^\dagger \hat{a}_2)]$$
# 作用在生成算符 $\hat{a}^\dagger$ 上的酉变换矩阵如下
# $$BS(\theta,\phi)\hat{a}^\dagger BS^\dagger(\theta,\phi) = U^T(\theta,\phi)\hat{a}^\dagger$$
# $$U(\theta, \phi) =            \begin{pmatrix}                \cos\left(\theta\right)           & -e^{-i\phi} \sin\left(\theta\right) \\                e^{i\phi} \sin\left(\theta\right) & \cos\left(\theta\right)             \\            \end{pmatrix}$$
# 其中，$\theta, \phi$ 对应 ``inputs`` 两个参数，而``wires``的参数表示作用的两个空间mode（数据类型为``List[int]``）。
#
# 特殊的，定义了若干``inputs``只有一个参数的bs门：

# %% [markdown]
# - ``bs_theta``：指定 $\phi = \pi/2$ 时，单参数 $\theta$ 可调分束器。
#
# 作用在生成算符 $\hat{a}^\dagger$ 上的酉变换矩阵如下，
# $$BS(\theta) \hat{a}^\dagger BS^\dagger(\theta) = U^T(\theta)\hat{a}^\dagger$$
#
# $$U(\theta) =            \begin{pmatrix}                \cos\left(\theta\right)  & i\sin\left(\theta\right) \\                i\sin\left(\theta\right) &  \cos\left(\theta\right) \\            \end{pmatrix}$$

# %% [markdown]
# - ``bs_phi``：指定 $\theta = \pi/4$ 时，单参数 $\phi$ 可调分束器。
#
# 作用在生成算符 $\hat{a}^\dagger$ 上的酉变换矩阵如下
# $$BS(\phi)\hat{a}^\dagger BS^\dagger (\phi) = U^T(\phi)\hat{a}^\dagger$$
# $$  U(\phi) =            \begin{pmatrix}                \frac{\sqrt{2}}{2} & -\frac{\sqrt{2}}{2}e^{-i\phi} \\                \frac{\sqrt{2}}{2}e^{i\phi}  &  \frac{\sqrt{2}}{2} \\            \end{pmatrix}$$

# %% [markdown]
# - ``bs_rx`` ：Rx 型分束器,
#
# 作用在生成算符 $\hat{a}^\dagger$ 上的酉变换矩阵如下,
# $${R_x}(\theta)\hat{a}^\dagger{R_x}^\dagger(\theta) = U^T(\theta)\hat{a}^\dagger$$
#
# $$    U(\theta) =            \begin{pmatrix}                \cos\left(\frac{\theta}{2}\right)  & i\sin\left(\frac{\theta}{2}\right) \\                i\sin\left(\frac{\theta}{2}\right) & \cos\left(\frac{\theta}{2}\right)  \\            \end{pmatrix}$$

# %% [markdown]
# - ``bs_ry`` : Ry 型分束器,
#
# 作用在生成算符 $\hat{a}^\dagger$ 上的酉变换矩阵如下,
# $$R_y(\theta)\hat{a}^\dagger R_y^\dagger(\theta) = U^T(\theta)\hat{a}^\dagger$$
#
# $$U(\theta) =            \begin{pmatrix}                \cos\left(\frac{\theta}{2}\right) & -\sin\left(\frac{\theta}{2}\right) \\                \sin\left(\frac{\theta}{2}\right) & \cos\left(\frac{\theta}{2}\right)  \\            \end{pmatrix}$$

# %% [markdown]
# - ``bs_h`` ：H型分束器, 即指定 $\phi = 0$
#
# 作用在生成算符 $\hat{a}^\dagger$ 上的酉变换矩阵如下,
#
# $$H(\theta)\hat{a}^\dagger H^\dagger(\theta) = U^T(\theta)\hat{a}^\dagger$$
# $$U(\theta) =            \begin{pmatrix}                \cos\left(\frac{\theta}{2}\right) & \sin\left(\frac{\theta}{2}\right)  \\                \sin\left(\frac{\theta}{2}\right) & -\cos\left(\frac{\theta}{2}\right) \\            \end{pmatrix}$$

# %% [markdown]
# - ``h``：H型50:50分束器, 即指定 $ \theta = \pi/2$ 时的 ``bs_h`` (或 $ \phi = 0, \theta = \pi/4 $ 时的 ``bs``)
#
# 作用在生成算符 $\hat{a}^\dagger$ 上的酉变换矩阵如下，
#
# $$H\hat{a}^\dagger H^\dagger = U^T\hat{a}^\dagger$$
# $$U = \frac{\sqrt{2}}{2}\begin{pmatrix}
# 1&1\\
# 1&-1\\
# \end{pmatrix}$$

# %% [markdown]
# - ``dc`` ：50:50 定向耦合器, 即指定 $ \phi = \pi/2, \theta = \pi/4 $ 时的 ``bs``。
#
# 作用在生成算符 $\hat{a}^\dagger$ 上的酉变换矩阵如下
#
# $$DC\ \hat{a}^\dagger DC^\dagger = U^T\hat{a}^\dagger$$
# $$    U =\frac{\sqrt{2}}{2}\begin{pmatrix}
# 1&i\\
# i&1 \end{pmatrix}$$

# %% [markdown]
# 与 ``h`` 相比，``dc`` 会改变相位，因而虽然分束比例都是50：50，末态振幅并不相同。

# %%
cir = dq.QumodeCircuit(2, init_state=[1, 0])
cir.h(wires=[0, 1])
prob_h = cir(is_prob=True)
amplitude_h = cir(is_prob=False)

print('通过H型50:50分束器后末态概率分布为:', prob_h)
print('通过H型50:50分束器后末态振幅为:', amplitude_h)

cir = dq.QumodeCircuit(2, init_state=[1, 0])
cir.dc(wires=[0, 1])
prob_dc = cir(is_prob=True)
amplitude_dc = cir(is_prob=False)

print('通过50:50 定向耦合器后末态概率分布为:', prob_dc)
print('通过50:50 定向耦合器后末态振幅分布为:', amplitude_dc)

# %% [markdown]
# - ``mzi`` ：马赫-曾德尔干涉仪（Mach-Zehnder interferometer）采用移相器-分束器-移相器-分束器的结构（先 $\phi$后 $\theta$）,
# 对应的酉算符表示如下
#
# $$MZI(\theta, \phi) = BS(\frac{\pi}{4}, \frac{\pi}{2})(PS(\theta)\otimes I)BS(\frac{\pi}{4}, \frac{\pi}{2})
# (PS(\phi)\otimes I)$$
# 作用在生成算符 $\hat{a}^\dagger$ 上的酉变换矩阵如下
# $$MZI(\theta,\phi)\hat{a}^\dagger MZI^\dagger(\theta,\phi) = U^T(\theta,\phi)\hat{a}^\dagger$$
# $$MZI_{PT} = ie^{i\theta/2}            \begin{pmatrix}                e^{i\phi} \sin\left(\frac{\theta}{2}\right) & \cos\left(\frac{\theta}{2}\right)  \\                e^{i\phi} \cos\left(\frac{\theta}{2}\right) & -\sin\left(\frac{\theta}{2}\right) \\            \end{pmatrix}$$

# %% [markdown]
#
# 可以通过参数 ``phi_first=False`` 切换至另一种分束器-移相器-分束器-移相器的结构 （先 $\theta$后 $\phi$）, 对应的酉变换矩阵如下
#
# $$
# MZI_{TP} =
# ie^{i\theta/2}
# \begin{pmatrix}
# e^{i\phi}\sin{\frac{\theta}{2}}&e^{i\phi}\cos{\frac{\theta}{2}}\\
# \cos{\frac{\theta}{2}}&-\sin{\frac{\theta}{2}}\\
# \end{pmatrix}
# $$
#

# %%
cir = dq.QumodeCircuit(nmode=3, init_state=[1, 0, 1])
cir.ps(wires=0, inputs=0)  # 相位角为0，作用第0个mode上
cir.ps(1, 0)  # 也可省略参数名
cir.bs_theta([0, 1], torch.pi / 4)  # 单参数theta可调分束器，theta为pi/4 作用在第0、1个mode上
cir.h(wires=[1, 2])  # H型50:50分束器
cir.bs_rx(wires=[1, 2])  # Rx型分束器
cir.bs_ry(wires=[0, 1])  # Ry型分束器
cir.dc(wires=[1, 2])  # 50:50定向耦合器
cir.mzi(wires=[0, 1])  # mzi干涉仪

# %% [markdown]
# 通过调用 ``draw()`` 函数实现线路可视化：

# %%
cir.draw()

# %% [markdown]
# 通过调用 ``get_unitary()`` 函数获取线路酉矩阵：

# %%
cir.get_unitary()


# %% [markdown]
# 另外，支持用户添加任意自定义的酉矩阵门，通过 ``any`` 或 ``clements``来实现。
# ``any`` 直接将酉矩阵作用于线路，支持自动微分梯度的运算；而 ``clements`` 会先将酉矩阵分解为Clements架构的线路参数，再把对应的Clements网络作用在线路上，是一种对应的物理实现，暂不支持自动微分。
#
# 以下展示了初态为 $ \left |1,0,1\right \rangle $ 的光量子线路通过优化``any``门参数得到末态全部为 $ \left |1,1,0\right \rangle $ 的实例。


# %%
from deepquantum.qmath import is_unitary
from torch import nn


# 通过旋转矩阵构建 3x3 酉矩阵
def unitary_3x3(alpha, beta, gamma, delta):
    r1 = torch.stack(
        [
            torch.cos(alpha),
            -torch.sin(alpha),
            torch.tensor(0),
            torch.sin(alpha),
            torch.cos(alpha),
            torch.tensor(0),
            torch.tensor(0),
            torch.tensor(0),
            torch.tensor(1),
        ]
    ).reshape(3, 3)

    r2 = torch.stack(
        [
            torch.cos(beta),
            torch.tensor(0),
            torch.sin(beta),
            torch.tensor(0),
            torch.tensor(1),
            torch.tensor(0),
            -torch.sin(beta),
            torch.tensor(0),
            torch.cos(beta),
        ]
    ).reshape(3, 3)

    r3 = torch.stack(
        [
            torch.tensor(1),
            torch.tensor(0),
            torch.tensor(0),
            torch.tensor(0),
            torch.cos(gamma),
            -torch.sin(gamma),
            torch.tensor(0),
            torch.sin(gamma),
            torch.cos(gamma),
        ]
    ).reshape(3, 3)

    u = torch.matmul(torch.matmul(r1, r2), r3)

    # 加入全局相位，any门需要输入复数矩阵
    unitary = u * torch.exp(1j * delta)
    return unitary


# 生成随机角度作为初始参数，构建酉矩阵。any门支持梯度运算
para = nn.Parameter(torch.rand(4, requires_grad=True))
unitary = unitary_3x3(para[0], para[1], para[2], para[3])

# 检查是否为酉矩阵
print(is_unitary(unitary))


def get_prob_110(para):
    unitary = unitary_3x3(para[0], para[1], para[2], para[3])

    cir = dq.QumodeCircuit(nmode=3, init_state=[1, 0, 1])
    cir.any(wires=[0, 1, 2], unitary=unitary)
    x = cir(is_prob=True)

    # 得到末态为1,1,0的概率
    return x[dq.FockState([1, 1, 0])]


# 使用Adam优化器
optimizer = torch.optim.Adam([para], lr=0.1)
for _ in range(100):
    optimizer.zero_grad()
    prob_110 = get_prob_110(para)
    loss = torch.abs(1 - prob_110)
    if loss < 1e-5:
        break
    loss.backward()  # 反向传播
    optimizer.step()  # 更新参数
print('梯度下降优化后末态为110的概率为:', get_prob_110(para))

cir.draw()

# %%
# clements门不支持梯度
para = torch.rand(4)
unitary = unitary_3x3(para[0], para[1], para[2], para[3])

# 检查是否为酉矩阵
is_unitary(unitary)

cir = dq.QumodeCircuit(nmode=3, init_state=[1, 0, 1])
cir.clements(wires=[0, 1, 2], unitary=unitary)
cir.draw()

# %% [markdown]
# 给线路添加量子门的逻辑是将实例化的``Gate``类添加至 ``QumodeCircuit.operators``。
# 它包含了线路所有量子门的操作, 可以对具体的门调用 ``get_unitary`` 查看局部的酉矩阵：

# %%
# 实例化一个单参数theta可调分束器，theta为pi/4 作用在第0、1个mode上
from deepquantum.photonic.gate import BeamSplitterTheta

bs_theta = BeamSplitterTheta(nmode=3, wires=[0, 1], inputs=torch.pi / 4)
print('实例化的单参数theta可调分束器为:', bs_theta)
print('对应的酉矩阵为:', bs_theta.get_unitary())

cir = dq.QumodeCircuit(nmode=3, init_state=[1, 0, 1])
cir.ps(wires=0, inputs=0)  # 相位角为0，作用第0个mode上
cir.ps(1, 0)  # 也可省略参数名
cir.bs_theta([0, 1], torch.pi / 4)  # 单参数theta可调分束器，theta为pi/4 作用在第0、1个mode上
cir.h(wires=[1, 2])  # H型50:50分束器

print(cir.operators)

# 第3个operator等价于刚实例化的bs_theta
print(cir.operators[2])
print(cir.operators[2].get_unitary())

# %% [markdown]
# #### 前向演化
#
# 调用前向函数对线路进行演化。
# 可以通过改变 ``is_prob`` 的值以控制返回的类型：
#
# ``is_prob=None`` （默认）：返回量子线路对应的酉矩阵
#
# ``is_prob=True`` ：返回末态的概率分布
#
# ``is_prob=False`` ：返回末态的振幅分布
#
#

# %%
cir = dq.QumodeCircuit(nmode=3, init_state=[1, 0, 1])
cir.ps(wires=0, inputs=0)  # 相位角为0，作用第0个mode上
cir.ps(1, 0)  # 也可省略参数名
cir.bs_theta([0, 1], torch.pi / 4)  # 单参数theta可调分束器，theta为pi/4 作用在第0、1个mode上
cir.h(wires=[1, 2])  # H型50:50分束器

print(cir())
print(cir(is_prob=True))
print(cir(is_prob=False))

# %% [markdown]
# 支持通过 ``data`` 输入线路中 ``encode=True`` 门的参数，通过 ``state`` 指定初态，对线路进行演化：

# %%
cir2 = dq.QumodeCircuit(2, init_state=[1, 0, 1])
cir2.ps(wires=0, encode=True)  # 相位角为参数，作用第0个mode上
cir2.ps(1, encode=True)  # 也可省略参数名
cir2.bs_theta([0, 1], encode=True)  # theta为参数，phi为定值pi/2 作用在第0、1个mode上

# 构建data作为输入参数
npara = 3
data = torch.randn(npara)
print('线路参数为:', data)

# 完成前向
cir2(data)
cir2.draw()

# %%
# 指定初态前向演化
print(cir2(state=[0, 2, 0]))

# 同时指定线路参数和初态前向演化，并返回概率分布
cir2(data, state=[1, 1, 1], is_prob=True)

# %% [markdown]
# #### 采样测量
#
# 可以对线路进行测量，返回的结果是字典或者字典的列表，字典的key是Fock态，value是对应测量到的次数，shots默认为1024。

# %%
cir = dq.QumodeCircuit(nmode=3, init_state=[1, 0, 1])
cir.ps(wires=0)  # 作用第0个mode上
cir.ps(1, 0)  # 也可省略参数名
cir.bs_theta([0, 1])  # 单参数theta可调分束器，作用在第0、1个mode上
cir.h(wires=[1, 2])  # H型50:50分束器
cir()

cir.measure()

# %% [markdown]
# 设定 ``with_prob=True`` 同时返回理论期望值：

# %%
cir.measure(with_prob=True)

# %% [markdown]
# 通过设定 ``wires`` 进行部分测量：

# %%
cir.measure(wires=[0, 1])

# %% [markdown]
# 如需要对量子线路进行马尔科夫链蒙特卡洛采样，打开 ``mcmc=True`` 开关即可。
#
# 通常只在前向返回酉矩阵，即默认 ``is_prob=None`` 的情况下使用MCMC采样，因为其他情况做前向时已经计算了全空间理论的概率分布。

# %%
cir()
cir.measure(mcmc=True)

# %% [markdown]
# 通过 ``get_amplitude()`` 或 ``get_prob()`` 获得指定末态的振幅/概率：

# %%
print(cir.get_amplitude([1, 1, 0]))
print(cir.get_prob([1, 0, 1]))

# %% [markdown]
# ### 支持batch输入

# %% [markdown]
# #### 初态的batch输入

# %% [markdown]
# 无线路参数输入的情况：

# %%
# 构建batch的初态
batch_state = torch.randint(0, 3, (4, 2))
print('初态为:', batch_state)

cir = dq.QumodeCircuit(nmode=2, init_state=batch_state)
cir.bs_theta([0, 1])

unitary = cir()
print('线路对应酉矩阵为:', unitary)

# 测量并输出结果
cir.measure()

# %% [markdown]
# 有线路参数时：

# %%
# 构建batch的初态
batch_state = torch.randint(0, 3, (4, 2))
print('初态为:', batch_state)

cir = dq.QumodeCircuit(nmode=2, init_state=batch_state)
cir.bs_theta([0, 1], encode=True)
cir.ps(0, encode=True)

# 构建一组线路参数
para = torch.randn(1, 2)  # 1组数据，2个参数
unitary = cir(para)
print('线路对应酉矩阵为:', unitary)

# 测量并输出结果
cir.measure()

# %% [markdown]
# #### 线路参数的batch输入

# %%
# 构建batch的线路参数
batch_size = 4
npara = 1
batch_para = torch.randn(batch_size, npara)
print('线路参数为:', batch_para)

cir = dq.QumodeCircuit(nmode=2, init_state=[0, 1])
cir.bs_theta([0, 1], encode=True)

unitary = cir(data=batch_para)
print('线路对应酉矩阵为:', unitary)

# 测量并输出结果
cir.measure()

# %% [markdown]
# 注意： 当初态和线路参数都为带batch的输入时，线路会认为每组参数是一对一的，例如初态的第一组参数对应线路的第一组参数，因而batch size需要一致。

# %%
# 构建batch初态和线路参数
batch_size = 4
nmode = 2
npara = 1
batch_state = torch.randint(0, 2, (batch_size, nmode))
batch_para = torch.randn(batch_size, npara)
print('batch数为:', batch_size)
print('初态shape为:', batch_state.shape)
print('线路参数shape为:', batch_para.shape)


cir = dq.QumodeCircuit(nmode=nmode, init_state=batch_state)
cir.bs_theta([0, 1], encode=True)

unitary = cir(data=batch_para)
print('线路对应酉矩阵为:', unitary)

# 测量并输出结果
cir.measure()

# %% [markdown]
# ### 硬件模型与参数高斯噪声
#
# 先构建理想线路，再通过 ``set_hardware_model(model)`` 配置硬件模型，之后仍正常调用线路。
# ``HardwareModel().gaussian(mu=0, sigma=0.1)`` 为支持的控制参数添加均值为 ``mu``、标准差为 ``sigma`` 的高斯噪声，不修改门的理想参数。
# 原来在线路和门上设置的 ``noise``、``mu``、``sigma`` 已由此接口替代。
#
# 数值 ``sigma=0`` 表示固定偏置，只加 ``mu``，不抽样。
# 传入 Tensor 或 ``torch.nn.Parameter`` 时，``sigma`` 是动态参数，即使当前为零也保留抽样路径和对应梯度。
# 用 ``vmap`` 批量扫描包含零和非零的噪声强度时，各模型应统一使用 Tensor 或 Parameter，并保持相同的模型结构。

# %%
cir_n = dq.QumodeCircuit(nmode=3, init_state=[1, 0, 1])
cir_n.ps(wires=0, encode=True)
cir_n.ps(1, encode=True)
cir_n.bs_theta([0, 1], encode=True)

model = dqp.HardwareModel(seed=42).gaussian(mu=0.3, sigma=0.2)
cir_n.set_hardware_model(model)

# 定义线路参数，并前向演化保存末态
para = torch.randn(3)
final_state_n = cir_n(para, is_prob=False)

print('采样结果为：', cir_n.measure(with_prob=True))

# %% [markdown]
# 也可以按门类型和模式选择参数，或用 ``on(gate)`` 选择具体的门实例。
# 同一门、同一参数的同类噪声由后配置覆盖前配置。
# 例如，`model.on(mzi).theta` 跟随指定的 MZI 实例，`model.mzi([0, 1], index=0).theta` 选择顶层线路中作用于这对端口的第一个 MZI。
# `index` 从 0 开始，只计算类型和端口都匹配的门。
# 下面单独配置第一个移相器和分束器，第二个移相器仍使用全局配置。

# %%
cir_n = dq.QumodeCircuit(nmode=3, init_state=[1, 0, 1])
cir_n.ps(wires=0, encode=True)
cir_n.ps(1, encode=True)
cir_n.bs_theta([0, 1], encode=True)

model = dqp.HardwareModel(seed=42).gaussian(mu=0.3, sigma=0.2)
model.ps(0).theta.gaussian(mu=0.2, sigma=0)
model.on(cir_n.operators[2]).gaussian(mu=0, sigma=0.3)
cir_n.set_hardware_model(model)

# 定义线路参数，并前向演化保存末态
para = torch.randn(3)
final_state_n = cir_n(para, is_prob=False)

print('采样结果为：', cir_n.measure(with_prob=True))

# %% [markdown]
# 与无噪声的情况进行比较，计算保真度：

# %%
# 设置无噪声线路
cir = dq.QumodeCircuit(nmode=3, init_state=[1, 0, 1])
cir.ps(0, encode=True)
cir.ps(1, encode=True)
cir.bs_theta([0, 1], encode=True)

final_state = cir(para, is_prob=False)

print('采样结果为：', cir.measure(with_prob=True))

# 计算fidelity
f = 0
for key in final_state_n:
    f += final_state_n[key].conj() * final_state[key]
fidelity = torch.abs(f) ** 2
print('加入噪声后的保真度为：', fidelity)

# %% [markdown]
# ### 光损失
#
# 可以用 ``cir.loss_t(wires, inputs)`` 或 ``cir.loss_db(wires, inputs)`` 手动插入损耗通道，也可以通过 ``HardwareModel`` 在输入、输出或选中门的前后配置损耗。
# ``t`` 是初始透射率，``db`` 是以 dB 表示的初始损耗，两者只需指定一个。
# 固定或编码的损耗直接使用给定的透射率或 dB，可训练器件的内部角度满足 $t=\cos^2(\theta/2)$。
#
# 下面两种方式同时使用，实际损耗依次叠加。
# ``draw()`` 只显示手动插入的通道，不显示硬件模型的插件。
# 同一位置的同类插件由后配置覆盖前配置，输入/输出损耗按模式分别覆盖。

# %%
cir_loss = dq.QumodeCircuit(2, 'vac', backend='gaussian')
cir_loss.s(0, r=0.4)
cir_loss.bs([0, 1], [0.3, 0.2])
cir_loss.loss_t(1, 0.95)  # 手动插入，可在线路图中显示

model = dqp.HardwareModel()
model.input(0).loss(t=0.9)
model.bs().after.loss(t=0.98)
model.output().loss(db=0.5, requires_grad=True)
cir_loss.set_hardware_model(model)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
cir_loss.to(device=device, dtype=torch.double)
cov, mean = cir_loss()
print(cov.shape, mean.shape)

# %% [markdown]
# 绑定后调用 ``cir.to(device=..., dtype=...)`` 会同时转换线路和硬件模型。
# 高斯噪声的 ``mu/sigma`` 可以传入 ``torch.nn.Parameter``，损耗则通过 ``requires_grad=True`` 注册可训练的 ``theta``。
# 优化器更新的是内部 ``theta``，不是初始化时传入的 ``t/db``，因此有限实数角度对应的透射率始终在 $[0,1]$ 内。
# 绑定模型后，通过 ``cir.parameters()`` 将这些参数交给优化器。
#
# 损耗支持 Gaussian、Bosonic、Fock 基矢、Fock 密度矩阵（`basis=False, den_mat=True`）和密度算符的 Bargmann 核（`den_mat=True`）。
# 暂不支持 Fock 纯态张量、MPS 和分布式纯态。
# ``cir.set_hardware_model(None)`` 可移除模型，但会保留手动插入的通道。

# %% [markdown]
# ### 单模 OPA：分布式压缩与损耗信道
#
# OPA 可作为压缩光源，也可放在读出之前放大选定 quadrature。
# 这里使用单模、未耗尽经典泵浦、均匀压缩与真空损耗模型。
#
# `cir.opa(wires, r=None, theta=None, loss=None, convention='theta', encode=False)` 的 `r`、`theta` 与压缩门 `cir.s` 一致。
# 正 `r`、`theta=0` 压缩 x 并放大 p；`theta=torch.pi` 放大 x。
# `loss` 是器件内部的分布式损耗，`convention` 指定它的单位：`'theta'` 为内部角度，`'t'` 为关泵功率透射率，`'db'` 为关泵功率损耗 dB。
# 指定部分参数时，省略的 `theta` 为 0，省略的 `loss` 为零损耗，省略的 `r` 随机初始化。
#
# 下面制备压缩光，再通过 `HardwareModel` 加上器件出口之后的外部损耗：
#

# %%
cir_opa = dq.QumodeCircuit(1, 'vac', backend='gaussian')
cir_opa.opa(0, r=0.6, theta=0.0, loss=0.5, convention='db')
model_opa = dqp.HardwareModel()
model_opa.opa(0).after.loss(t=0.9)
cir_opa.set_hardware_model(model_opa)
cir_opa.double()
cov_opa, mean_opa = cir_opa()
print(cov_opa.shape, mean_opa.shape)  # (1, 2, 2), (1, 2, 1)
print('Output variances =', cov_opa[0].diagonal())

# %% [markdown]
# 实验中也可以通过 `cir.opa_db(wires, gain_db=..., theta=..., loss_db=...)` 配置。
# `gain_db` 是沿放大轴、从器件输入到输出的相干种子净功率增益，包含本器件内的分布式损耗；`loss_db` 是相同参考面之间的关泵功率损耗。
# 增益应来自平均场或扣除自发背景的种子功率，且不包含另外建模的外部输入、输出损耗。
# 如果测的是“开泵输出 / 关泵输出”的增益 dB，先减去 `loss_db` 再传给 `gain_db`。
# 真空输出的压缩 dB 与这里的种子增益是不同实验量。
#
# 例如，接收前面的状态，并在 x 同相探测前放大 x：
#

# %%
cir_opa_readout = dq.QumodeCircuit(1, [cov_opa, mean_opa], backend='gaussian')
cir_opa_readout.opa_db(0, gain_db=6.0, theta=torch.pi, loss_db=0.5)
cir_opa_readout.loss_t(0, 0.8)  # 后续探测链的功率透射率
cir_opa_readout.double()
cov_opa_readout, mean_opa_readout = cir_opa_readout()
print('Readout x variance =', cov_opa_readout[0, 0, 0])

# %% [markdown]
# 优化器训练 `r`、`theta` 和有符号损耗角 `loss_theta`。
# `cir.opa(0)` 或 `cir.opa_db(0)` 随机初始化三个可训练参数；传入具体数值时，三者均为固定 buffer。
# 需要指定初值并训练时，可用 `cir.add(dqp.OPA([r, theta, loss], convention='db', requires_grad=True))`；多模线路同时设置该操作的 `nmode`、`wires`。
# 优化器使用 `cir.parameters()`。
#
# `encode=True` 每次消耗三项数据：`opa` 使用 `[r, theta, loss]`，`opa_db` 使用 `[gain_db, theta, loss_db]`。
# 标定放大轴时要求 `gain_db + loss_db >= 0`，关泵点允许净增益等于负的关泵损耗。
# 固定值和编码值保留输入的透射率或 dB 坐标，在无损点也可以直接对它们求导。
# 下面对实验格式的编码数据求梯度：
#

# %%
cir_opa_encode = dq.QumodeCircuit(1, 'vac', backend='gaussian')
cir_opa_encode.opa_db(0, encode=True)
cir_opa_encode.double()
data_opa = torch.tensor([6.0, 0.2, 0.5], dtype=torch.double, requires_grad=True)
cov_opa_encode, _ = cir_opa_encode(data=data_opa)
cov_opa_encode.sum().backward()
print(data_opa.grad)  # 三个输入参数的梯度

# %% [markdown]
# TDM 线路在各时间步共享 OPA 的固定参数。
# 若设置 `encode=True`，每步读取三个控制参数。
# 下面在空间输入和延时环内分别放置 OPA，读取时间片 0 和 2 的联合输出态。
#

# %%
cir_opa_tdm = dq.QumodeCircuit(1, 'vac', backend='gaussian')
cir_opa_tdm.opa(0, convention='db', encode=True)
cir_opa_tdm.delay(0, ntau=2, inputs=[0.3, 0.1], loop_gates=[dqp.OPA([0.1, 0.2, 0.2], convention='db')])
cir_opa_tdm.double()
data_opa_tdm = torch.tensor([[0.3, 0.0, 0.5], [0.4, 0.1, 0.6], [0.5, 0.2, 0.7]], dtype=torch.double)
cov_opa_tdm, mean_opa_tdm = cir_opa_tdm.tdm_substate([0, 2], data=data_opa_tdm)
print(cov_opa_tdm.shape, mean_opa_tdm.shape)  # (1, 4, 4), (1, 4, 1)

# %% [markdown]
# `model.opa().r`、`.theta`、`.loss_theta` 可分别配置三个内部参数的噪声。
# `model.delay().opa(index=0)` 选择环内 OPA，`before/after.loss(...)` 设置完整器件前后的外部损耗。
#
# 支持 Gaussian、Bosonic、TDM 全局展开及带 Homodyne 测量的逐步演化；`tdm_substate()` 支持 Gaussian 和 Bargmann。
# OPA 也支持 Fock 密度矩阵（`basis=False, den_mat=True`）和密度算符的 Bargmann 核（`den_mat=True`）。
# Bargmann 演化不截断，Fock 路径在每个信道输出处保留指定 cutoff 内的矩阵元，不自动归一化。
# `model.opa().submodes(relative_r=[1, 0.3])` 设置各正交基模的增益比例，也可传入正交系数行。
# `relative_r` 只缩放增益，所有正交基模共享器件分布损耗，包括零增益模式。
# 这对应固定增益基底和模式无关损耗；有损 OPA 的输出光子数不能直接使用理想压缩的 `relative_nbar` 换算。
# 含显式信道的线路不能仅用 `get_symplectic()` 表示；需要局部信道矩阵时，调用 `OPA.update_transform_xy()`。
#
# 如需改变正交分量归一化，应先调用 `dqp.set_hbar(...)`、`dqp.set_kappa(...)`，再建立状态和线路。
# 这些设置不会自动转换已有的状态张量。
#

# %% [markdown]
# ### 不完美光源与正交基模
#
# `nmode` 仍表示空间模式数，正交基模用于描述每个空间模式内的时频等自由度。
# `cir.thermal(wires, nbar=...)` 或 `purity=...` 在所有门之前制备热态，默认占据第一个正交基模。
# `model.input(wires).submodes(c)` 设置已有输入态的模式系数。
# `model.s(wires).submodes(relative_r=...)` 设置各正交基模的压缩比例，线路的 `r` 对应第一个模式。
# 也可以用 `relative_nbar=...` 从同一标定点、校正损耗后的各模平均光子数标定压缩比例（真空输入，不归一化）。
#
# 下面在两个正交基模中配置压缩光，并给第一个空间输入添加热混合。
# 含正交基模的线路默认返回 `SubmodeResult`，独立模式组会分别演化，`to_joint()` 可获取完整联合态。

# %%
cir_source = dq.QumodeCircuit(2, 'vac', backend='gaussian')
cir_source.thermal(0, purity=0.9)
cir_source.s(0, r=0.4)
cir_source.s(1, r=0.3, theta=torch.pi)
cir_source.bs([0, 1], [torch.pi / 4, 0.0])
model_source = dqp.HardwareModel().s().submodes(relative_r=[1.0, 0.3])
cir_source.set_hardware_model(model_source)
state_source = cir_source()
print(state_source.nmode, state_source.nsubmode)  # 2 个空间模式，每个含 2 个正交基模

# %% [markdown]
# `delay_coefficients` 将频谱和延时转换为共同正交基中的系数，支持每路独立的频谱及采样网格。
# 频率单位为 Hz，延时单位为秒，谱相位单位为弧度。
# 传入线性强度谱 `intensity` 与可选的 `phase`，或直接传入复振幅谱 `amplitude`，各路按频率积分自动归一化。
# 省略 `phase` 时采用零谱相位，频段之外按零处理。
# 使用 float64 频率数组，函数返回 CPU 上的 complex128 系数。
# 源和本振应放在同一次调用中，以使用同一组正交基模。
#
# 下面用两个不同采样网格描述有相对延时的单光子，计算平衡分束器后的符合概率。
# `cir.single_photon` 还接受 `density_matrix` 或 `factor` 配置单光子混态，需要 `basis=False, den_mat=True`。

# %%
frequency_source = [torch.linspace(199.4e12, 200.6e12, n, dtype=torch.float64) for n in (601, 801)]
intensity_source = [torch.exp(-0.5 * ((nu - 200e12) / 1e11).square()) for nu in frequency_source]
coefficients_source = dqp.delay_coefficients(
    [0.0, 0.5e-12], frequency_hz=frequency_source, intensity=intensity_source, phase=0.0
)
cir_photon = dq.QumodeCircuit(2, 'vac', cutoff=3, basis=False)
cir_photon.single_photon(0, coefficients=coefficients_source[0])
cir_photon.single_photon(1, coefficients=coefficients_source[1])
cir_photon.bs([0, 1], torch.tensor([torch.pi / 4, 0.0], dtype=torch.float64))
cir_photon.double()()
print(cir_photon.get_prob([1, 1]))

# %% [markdown]
# `post_select` 对指定空间输出的总光子数做 PNR 后选择，在本例中返回用 Fock 密度矩阵表示的条件态和事件概率。
# `keep` 指定保留的空间模式，`submode` 指定保留的正交基模，`lo` 则指定要保留的本振模式系数。
# `submode` 与 `lo` 二选一，均省略时保留全部正交基模。
#
# 这里在输出 1 探测到一个光子，保留输出 0 中与第一路输入同形的本振模式，再做 Homodyne。
# 在含正交基模的线路上，`quadrature_mean` 和 `quadrature_moments` 都读取本振选中的模式。
#
# 例如在 Gaussian 或 Bargmann 线路上，`cir.quadrature_moments([0, 1], [0, 0.63], powers=[(2, 2)], lo=[0.8, 0.6j])` 在线路 0 和 1 上用同一个复数本振模式读取联合四阶矩，返回形状为 `(batch, 1)`。
#
# 二维 `lo` 的每一行对应 `wires` 中同一位置的空间模式，每行自动归一化。
#
# Fock、Gaussian 和 Bosonic 线路还可以调用 `cir.measure_homodyne(..., lo=..., phi=...)` 采样。
# `lo` 默认选择第一个正交基模，`phi` 是额外的 quadrature 测量角度。

# %%
rho_source, probability_source = cir_photon.post_select(wires=1, photons=1, keep=0, lo=coefficients_source[0])
readout_source = dq.QumodeCircuit(1, rho_source)
readout_source()
samples_source = readout_source.measure_homodyne(shots=5, phi=0.0)
print(probability_source, samples_source.shape)  # 事件概率和 (5,)

# %% [markdown] tags=["hardware-readout-example"]
# ### 真实位移与 Homodyne 读出
#
# `cir.d_channel(wires, amplitude=..., phase=..., t=...)` 用辅助相干光实现位移，并包含耦合损耗。
# `amplitude` 是耦合前辅助光的实数振幅，平均光子数为 `amplitude**2`，`phase` 的单位为弧度。
# 默认 `convention='t'`，`t` 表示信号功率透射率，例如 `amplitude=3.0, t=0.99` 对应位移振幅 0.3。
# 使用 `convention='loss_theta'` 时，`t` 参数改为内部角度，透射率为 `cos(loss_theta / 2)**2`。
# 支持 Gaussian、Bosonic、Fock 密度矩阵（`basis=False, den_mat=True`）和密度算符的 Bargmann 核（`den_mat=True`）。
#
# `model.d_channel().amplitude`、`.phase` 和 `.loss_theta` 配置控制误差，`.submodes(c)` 设置辅助光模式。
# `encode=True` 读取 `[amplitude, phase, t]`，第三项按 `convention` 解释。
#
# 探测端用 `model.homodyne(wires).efficiency(eta)` 设置效率，用 `model.homodyne(wires).readout(gain=..., bias=..., noise_var=...)` 设置输出增益、偏置和电子噪声方差。
# `noise_var` 以输出单位的平方计。
# 下面配置真实位移和探测器，并采样 `phi=0` 的正交分量。
#

# %% tags=["hardware-readout-example"]
import deepquantum as dq
import deepquantum.photonic as dqp
import torch

cir_readout = dq.QumodeCircuit(1, 'vac', backend='gaussian')
cir_readout.s(0, r=0.4)
cir_readout.d_channel(0, amplitude=3.0, phase=0.0, t=0.99)
model_readout = dqp.HardwareModel(seed=7)
model_readout.homodyne(0).efficiency(0.85)
model_readout.homodyne(0).readout(gain=1.2, bias=0.05, noise_var=0.02)
cir_readout.set_hardware_model(model_readout)
cir_readout.double()
cir_readout()
cov_record, mean_record = cir_readout.homodyne_moments(0, phi=0.0)
print(mean_record.item(), cov_record.item())
torch.manual_seed(7)
samples_readout = cir_readout.measure_homodyne(shots=1024, phi=0.0)
print(samples_readout.shape, samples_readout.mean(), samples_readout.var())

# %% [markdown] tags=["hardware-readout-example"]
# `quadrature_moments` 计算探测前的光场矩。
# `homodyne_moments` 按实际标定的角度计算仪器读数的协方差和均值，计入探测损耗、增益、偏置和电子噪声。
# 上例在相同的角度比较读数矩与抽样统计量。
#
# 直接调用 `measure_homodyne(shots=..., phi=...)` 返回指定正交分量的样本。
# 先添加 `cir.homodyne(wires, phi=...)` 时，还会将每个 shot 的条件态保存到 `state_measured`。
# 有电子噪声时，条件态对应实际读出记录。
#
# `Homodyne` 的后选择参数 `samples` 形状为 `(batch, 1)`。
# 指定 `cov_m` 的 `Generaldyne` 接收 xxpp 顺序的 `samples`，`cov_m` 与输入态的协方差使用相同单位。
# `cov_m=None` 表示理想 x-homodyne。
#
# 含噪 Fock 条件测量需要 `basis=False, den_mat=True`。
# 含正交基模时，用 `lo` 指定本振在各基模上的复振幅。
# Gaussian 和 Bargmann 线路支持带本振的条件 Homodyne，测量后移除该端口的全部基模，在 `state_measured` 的对应位置补回真空。
# 未添加条件测量且 `phi=None` 时，Gaussian/Bosonic 路径返回联合 x/p Wigner 样本。
#

# %% tags=["hardware-readout-example"]
cir_condition = dq.QumodeCircuit(2, 'vac', backend='gaussian')
cir_condition.s2([0, 1], r=0.5)
cir_condition.homodyne(0, phi=0.0)
model_condition = dqp.HardwareModel().homodyne(0).efficiency(0.85)
model_condition.homodyne(0).readout(gain=1.2, bias=0.05, noise_var=0.02)
cir_condition.set_hardware_model(model_condition)
cir_condition.double()
cir_condition()
records_condition = cir_condition.measure_homodyne(shots=5)
cov_condition, mean_condition = cir_condition.state_measured
print(records_condition.shape, cov_condition.shape, mean_condition.shape)

# %% [markdown]
# ### 支持GPU计算
#
#

# %% [markdown]
# 由于DeepQuantum基于PyTorch框架，可以方便地进行GPU节点上的量子线路模拟。
#
# 首先检查环境是否支持cuda。
# 如果有NVIDIA的GPU但仍然返回 ``False`` ，常见的原因是未安装或未安装合适版本的 [CUDA](https://anaconda.org/nvidia/cuda) ，或安装的PyTorch为CPU-only版本。

# %%
torch.cuda.is_available()

# %% [markdown]
# PyTorch中，``to('cuda')`` 的机制是把实例化的``QumodeCircuit``模组（即量子态的数据和量子门的参数）放到GPU上。
#
# 如果对已经在GPU上的线路改变初态或量子门，需要重新 ``to``，或确保加入的数据参数已经在GPU上。

# %%
# 如cuda可用， 设定device为cuda
device = torch.device('cpu')
if torch.cuda.is_available():
    device = torch.device('cuda:0')

cir = dq.QumodeCircuit(nmode=nmode, init_state=[2, 0])
cir.bs_theta([0, 1], encode=True)

# 将线路转移到cuda上
cir.to(device)

# 因为前向时才加入线路参数，确保线路参数也存在cuda上
batch_para = batch_para.to(device)
print(batch_para)

unitary = cir(data=batch_para)
print('线路对应酉矩阵为:', unitary)

# 测量并输出结果
cir.measure()

# %% [markdown]
# ### Clements架构光量子线路

# %% [markdown]
# 内置了 ``Clements`` 类可以模拟任意的酉矩阵，通过 ``dq.Clements`` 直接调用。
# ``nmode`` 表示总的波导数目，``init_state`` 设置初始输入，``cutoff`` 表示对输出的结果做截断，``phi_first`` 表示不同MZI的构造， ``phi_first=True`` 表示PS-BS-PS-BS 结构。
# 参数噪声通过 ``set_hardware_model`` 配置。
# 下面是使用 ``Clements`` 类构建相同的CNOT光量子线路的例子。

# %% [markdown]
# 1. 构建6模Clements线路，这里没有指定参数，所以生成的是随机参数。

# %%
clements = dq.Clements(nmode=6, init_state=[1, 0, 1, 0, 0, 0], cutoff=3)
clements.draw()

# %% [markdown]
# 2. 使用Clements架构实现CNOT门，这里先将CNOT对应的光量子线路酉矩阵做分解映射成Clements参数，然后再加载这些参数。

# %%
# 使用Clements架构实现CNOT门
u6x6 = np.array(
    [
        [1, 0, 1, -1, 0, 0],
        [0, 1, 0, 0, 0, np.sqrt(2)],
        [1, 0, 0, 1, 1, 0],
        [-1, 0, 1, 0, 1, 0],
        [0, 0, 1, 1, -1, 0],
        [0, np.sqrt(2), 0, 0, 0, -1],
    ]
) / np.sqrt(3)
# 将酉矩阵分解成clements对应的参数
ud = dq.UnitaryDecomposer(u6x6)
mzi_info = ud.decomp()
# 构造clements线路实现CNOT门
data = clements.dict2data(mzi_info[2])  # encoding the 6x6 data
clements(data=data)
# 线路可视化
clements.draw()

# %% [markdown]
# 3. 通过 ``Clements.get_unitary()`` 来验证是否正确

# %%
abs(clements.get_unitary() - torch.tensor(u6x6)).sum()

# %% [markdown]
# ### 支持MPS计算
#
# 当内存成为模拟大规模量子线路瓶颈时，可以采用 MPS（Matrix Product State）功能。
# MPS模拟基于张量网络，通过局部的矩阵运算而不是全局矩阵的方式减少内存占用，输出末态的近似值。
#
# 在DeepQuantum光量子模块中，使用MPS模拟需要打开 ``QumodeCircuit(mps=True)`` 和 ``basis=False`` 开关，并自定义 ``chi`` 和 ``cutoff``。
# ``chi`` 是MPS中的bond dimension，表示局部矩阵的大小，``chi`` 越大精度越高；``cutoff`` 表示每模的光子数截断。
#
# 复用上文的Clements架构中构造的数据进行演示：

# %%
# 打开mps，chi设为5
cir = dq.QumodeCircuit(6, init_state=[0, 1, 1, 1, 0, 0], basis=False, mps=True, chi=5, cutoff=4)
clements = dq.Clements(nmode=6, init_state=[0, 1, 1, 1, 0, 0])

# 将clements ansatz合并进线路
cir += clements

# 得到Fock state tensor形式的末态
final_state_tensor = cir(data=data)

# 转换成Fock state vector，方便比较
final_state_mps = (
    dq.MatrixProductState(
        6, state=final_state_tensor, chi=cir.chi, qudit=cir.cutoff, normalize=cir.init_state.normalize
    )
    .full_tensor()
    .reshape([4] * 6)
)
print(final_state_mps.shape)

# %% [markdown]
# 与不打开mps时精确结果进行比较：

# %%
cir_precise = dq.QumodeCircuit(6, init_state=[0, 1, 1, 1, 0, 0])
cir_precise += clements

precise_dict = cir_precise(data=data, is_prob=False)

# 计算保真度
f = 0

for key in precise_dict:
    f += final_state_mps[tuple(key.state)].conj() * precise_dict[key]
fidelity = torch.abs(f) ** 2
print('保真度为：', fidelity)

# %% [markdown]
# 若要提高精度，考虑增大``chi``的取值：

# %%
# 打开mps，chi设为7
cir = dq.QumodeCircuit(6, init_state=[0, 1, 1, 1, 0, 0], basis=False, mps=True, chi=7, cutoff=4)
cir += clements

# 得到Fock state tensor形式的末态
final_state_tensor = cir(data=data)

# 转换成Fock state vector，方便比较
final_state_mps = (
    dq.MatrixProductState(
        6, state=final_state_tensor, chi=cir.chi, qudit=cir.cutoff, normalize=cir.init_state.normalize
    )
    .full_tensor()
    .reshape([4] * 6)
)

# 计算保真度
f = 0
for key in precise_dict:
    f += final_state_mps[tuple(key.state)].conj() * precise_dict[key]
fidelity = torch.abs(f) ** 2
print('保真度为：', fidelity)

# %% [markdown]
# 对于一个由矩阵乘积态表示的量子系统，由于无法高效地获得其完整的波函数，我们采用一种基于链式法则(chain-rule)的采样方法。
# 该方法通过从左到右逐个对每个mode进行条件采样，最终生成一个完整的样本，从而避免了对整个空间的直接处理。

# %%
cir = dq.QumodeCircuit(4, init_state=[1, 1, 1, 1], basis=False, mps=True, chi=5, cutoff=4)
for i in range(4):
    cir.ps(i)
cir.bs([0, 1])
cir.bs([2, 3])
cir.bs([1, 2])
cir()
samples = cir.measure(shots=100)
print(samples)

# %% [markdown]
# ## 基于高斯后端构建光量子线路

# %% [markdown]
# ###  构建连续变量光量子线路

# %% [markdown]
# 基于高斯后端的光量子线路演化的量子态是高斯态，高斯态的概念来源于连续变量光量子计算，它对应的wigner函数为多元高斯分布，比如相干态。\
# 这里用一对正交分量X、P的协方差矩阵和平均值来刻画连续变量中的量子态，协方差矩阵描述的正交分量X、P的顺序有两种，XXPP和XPXP，这里采用XXPP顺序，通过简单的矩阵行列交换可以实现两者之间的变换。
# 真空态对应的协方差矩阵为单位阵($\mathrm{cov}=\frac{\hbar}{4\kappa^2}I=I$，这里我们取$\hbar=2，\kappa=\frac{\sqrt{2}}{2}$)，对应的平均值都为0。\
# 通过Homodyne测量，设定测量角度为0或$\pi/2$得到的物理量是正交分量X或P的值，它们对应的分布满足边缘分布。

# %% [markdown]
# 通过`dqp.set_hbar` 和`dqp.set_kappa`可以设置$\hbar$和$\kappa$的值

# %%
dqp.set_hbar(hbar=1)
dqp.set_kappa(kappa=np.sqrt(2) / 2)
print(dqp.hbar, dqp.kappa)
dqp.set_hbar(hbar=2)  # 重新设置回原来值
dqp.set_kappa(kappa=np.sqrt(2) / 2)

# %% [markdown]
# 1. `GaussianState` 的使用
#
# `GaussianState` 作为高斯后端的一个类用来描述高斯态，它的`state`参数可以有两种输入，`'vac'`对应着真空高斯态，[cov, mean] 对应自定义的高斯态。
# `nmode` 参数对应着高斯态的模式数，它应该和输入的`state`维度匹配。
# `cutoff` 参数对应着截断数。
# 通过`GaussianState.cov`、`GaussianState.mean`可以得到对应的协方差和平均值信息。

# %%
gaussian_state_1 = dq.GaussianState(state='vac', nmode=2, cutoff=3)
gaussian_state_2 = dq.GaussianState(state=[torch.eye(4), torch.tensor([0] * 4)], nmode=2, cutoff=3)
print('state_1_cov_mean', gaussian_state_1.cov, gaussian_state_1.mean)
print('state_2_cov_mean', gaussian_state_2.cov, gaussian_state_2.mean)

# %% [markdown]
# 2. 高斯门的介绍
#
# 高斯线路中除了可加入之前的PS、BS等基础门，还有一些高斯门加入包括单模压缩门s、位移门d（包括x方向位移门和p方向位移门）、旋转门r、双模压缩门s2，它们对应的酉矩阵以及辛矩阵变换如下。
# - s：单模压缩门，
# 对应的酉算符表示如下
# $$S(z) = \exp[\frac{1}{2}(z^* \hat{a}^2-z{\hat{a}^\dagger}^2)]$$
# $$z=re^{i\theta}$$
# 作用在正交算符$\hat{x}$和$\hat{p}$上的辛变换如下
# $$S^{\dagger}(z)
# \begin{pmatrix}
# \hat{x} \\
# \hat{p}
# \end{pmatrix}
# S(z) = S(r,\theta)
# \begin{pmatrix}
# \hat{x} \\
# \hat{p}
# \end{pmatrix}$$
# $$S(r, \theta) =
# \begin{pmatrix}
# \cosh r-\sinh r\cos \theta &-\sinh r\sin  \theta\\
# -\sinh r\sin \theta &
# \cosh r+\sinh r\cos \theta
# \end{pmatrix}$$
#
# - d：位移门，
# 对应的酉算符表示如下
# $$D(\alpha) = \exp(\alpha \hat{a}^\dagger-\alpha^*\hat{a})$$
# $$\alpha=re^{i\theta}$$
# 作用在正交算符$\hat{x}$和$\hat{p}$上的辛变换如下
# $$D^\dagger(\alpha)
# \begin{pmatrix}
# \hat{x}\\
# \hat{p}
# \end{pmatrix}
# D(\alpha) =
# \begin{pmatrix}
# \hat{x}\\
# \hat{p}
# \end{pmatrix}+
# \frac{\sqrt{\hbar}}{\kappa}
# \begin{pmatrix}
# r\cos\theta\\
# r\sin\theta
# \end{pmatrix}$$
#
# - r：旋转门，
# 对应的酉算符表示如下
# $$R(\theta) = \exp(i\theta \hat{a}^\dagger \hat{a})$$
# 作用在正交算符$\hat{x}$和$\hat{p}$上的辛变换如下
# $$R^\dagger(\theta)
# \begin{pmatrix}
# \hat{x}\\
# \hat{p}
# \end{pmatrix}
# R(\theta) = S(\theta)
# \begin{pmatrix}
# \hat{x}\\
# \hat{p}
# \end{pmatrix}$$
# $$S(\theta) = \begin{pmatrix}
# \cos\theta & -\sin\theta\\
# \sin\theta & \cos\theta
# \end{pmatrix}$$
#
# - s2：双模压缩门，
# 对应的酉算符表示如下
# $$S_2(z) = \exp(z\hat{a}_1^\dagger\hat{a}_2^\dagger-z^*\hat{a}_1\hat{a}_2)$$
# $$z=re^{i\theta}$$
# 作用在正交算符$\hat{x}$和$\hat{p}$上的辛变换如下
# $$
# S_2^{\dagger}(r, \theta)
# \begin{pmatrix}
#     \hat{x}_1 \\
#     \hat{x}_2 \\
#     \hat{p}_1 \\
#     \hat{p}_2 \\
# \end{pmatrix}
# S_2(r, \theta)
# =
# S_2(r, \theta)
# \begin{pmatrix}
#     \hat{x}_1 \\
#     \hat{x}_2 \\
#     \hat{p}_1 \\
#     \hat{p}_2 \\
# \end{pmatrix}
# $$
# $$
# S_2(r, \theta) =
# \begin{pmatrix}
#     \cosh r & \cos\theta\sinh r & 0 & \sin\theta\sinh r  \\
#     \cos\theta\sinh r & \cosh r & \sin\theta\sinh r & 0  \\
#     0 & \sin\theta\sinh r & \cosh r & -\cos\theta\sinh r \\
#     \sin\theta\sinh r & 0 & -\cos\theta\sinh r & \cosh r \\
# \end{pmatrix}
# $$
# 对于Fock线路中的一般量子门，在高斯线路中作用在正交算符$\hat{x}$和$\hat{p}$上的辛变换如下
# $$S(\theta, \phi) = \begin{pmatrix}
# \mathrm{Re}(U) & -\mathrm{Im}(U)\\
# \mathrm{Im}(U) & \mathrm{Re}(U)
# \end{pmatrix}$$
# 其中$U$表示作用在生成算符$\hat{a}^\dagger$上的等效线性变换

# %% [markdown]
# `QumodeCircuit.s`，`QumodeCircuit.s2`中`wires`参数表示作用的波导，`r`参数表示压缩的振幅，`theta`参数表示压缩的角度\
# `QumodeCircuit.d`中`wires`参数表示作用的波导，`r`参数表示位移的振幅，`theta`参数表示位移的角度\
# `QumodeCircuit.r`中`wires`参数表示作用的波导，`inputs`参数表示旋转的角度

# %%
cir = dq.QumodeCircuit(nmode=2, init_state='vac', cutoff=3, backend='gaussian')
cir.s(wires=0, r=1, theta=0)
cir.s(wires=1, r=1, theta=0)
cir.r(0, inputs=0)
cir.r(1, inputs=0)
cir.s2([0, 1], theta=0)
cir.d(wires=0, r=1, theta=0)
cir.d(wires=1, r=1, theta=0)
cir.bs(wires=[0, 1], inputs=[np.pi / 4, np.pi / 4])
cir.draw()

# %% [markdown]
# `cir.get_symplectic()`可以得到线路对应的辛矩阵变换

# %%
cir.get_symplectic()

# %% [markdown]
# `QumodeCircuit.operators` 保存了所有的量子门操作，通过`get_symplectic`和`get_displacement`可以得到对应量子门的辛矩阵变换和位移变换。

# %%
cir.operators[0].get_symplectic(), cir.operators[0].get_displacement()

# %% [markdown]
# 3. 简单线路的构建和演化
#
# 这里构建2模线路，初始量子态为真空高斯态，经过3种高斯门演化之后得到另一个高斯态。
# S 表示单模真空压缩门，D表示位移门，BS是可调分束器。
# 通过设置`backend='gaussian'`可以进行高斯后端的演化得到协方差矩阵和平均值。

# %%
cir = dq.QumodeCircuit(nmode=2, init_state='vac', cutoff=3, backend='gaussian')
cir.s(wires=0, r=1)
cir.s(wires=1, r=1)
cir.d(wires=0, r=1)
cir.d(wires=1, r=1)
cir.bs(wires=[0, 1], inputs=[np.pi / 4, np.pi / 4])
state = cir()  # 线路演化后得到的高斯态用协方差矩阵和平均值刻画
print(state)

# %% [markdown]
# `cir.measure_homodyne` 对指定线路的正交分量进行测量，`shots`对应测量次数，`wires` 表示指定线路

# %%
measure_re = cir.measure_homodyne(shots=1024, wires=[0, 1])  # 对正交分量进行测量，这里的每个模对应一组正交分量X、P。
print(measure_re.shape)

# %% [markdown]
# 同时还可以计算每个线路的平均光子数和光子数方差

# %%
photon_mean, photon_var = cir.photon_number_mean_var()
print(photon_mean, photon_var)

# %% [markdown]
# 通过设置 `is_prob=True` 参数可以得到对应的Fock态概率分布，`detector='pnrd'` 表示使用粒子数分辨探测器，`detector='threshold'` 表示使用阈值探测器。

# %%
state = cir(is_prob=True, detector='threshold')  # 每个模式的 0/1 点击图样及其概率
print(state)

# %% [markdown]
# 4. 高斯线路的采样

# %% [markdown]
# 每次 `forward` 默认使用 `cir.detector`，显式传入的 `detector` 决定这次输出的读出方式。
# 返回高斯态和返回概率表时都遵循这一约定。
#
# `measure` 默认沿用本次输出的探测器，也可以为这一次采样指定 `detector`。
# 已有对应探测器的概率表时，直接从表中采样。
# 其余情况从已保存的高斯末态采样，默认使用链式法则，`mcmc=True` 使用马尔科夫链蒙特卡洛方法。

# %%
cir = dq.QumodeCircuit(nmode=2, init_state='vac', cutoff=3, backend='gaussian')
cir.s(wires=0, r=1)
cir.s(wires=1, r=1)
cir.d(wires=0, r=1)
cir.d(wires=1, r=1)
cir.bs(wires=[0, 1], inputs=[np.pi / 4, np.pi / 4])
state = cir(is_prob=True, detector='pnrd')
samples = cir.measure(shots=100)
print('使用概率分布进行采样', samples)
print('---------')

cir = dq.QumodeCircuit(nmode=2, init_state='vac', cutoff=3, backend='gaussian')
cir.s(wires=0, r=1)
cir.s(wires=1, r=1)
cir.d(wires=0, r=1)
cir.d(wires=1, r=1)
cir.bs(wires=[0, 1], inputs=[np.pi / 4, np.pi / 4])
cir()
samples = cir.measure(shots=100, mcmc=True)
print('使用mcmc进行采样', samples)
print('---------')
cir = dq.QumodeCircuit(nmode=2, init_state='vac', cutoff=3, backend='gaussian')
cir.s(wires=0, r=1)
cir.s(wires=1, r=1)
cir.d(wires=0, r=1)
cir.d(wires=1, r=1)
cir.bs(wires=[0, 1], inputs=[np.pi / 4, np.pi / 4])
cir()
samples = cir.measure(shots=100, mcmc=False)
print('使用chain-rule进行采样', samples)

# %% [markdown]
# ### 高斯玻色采样(GBS)

# %% [markdown]
# 基于压缩门和线性光学器件可以构建高斯玻色采样线路，通过`GaussianBosonSampling`可以使用高斯玻色采样模拟，`nmode`表示GBS线路的模数，`squeezing`表示第一列单模压缩门的压缩度，`cutoff`表示每条线路探测到的最大光子数+1，`'pnrd'`表示单光子分辨探测器，默认设为`'pnrd'`，`'threshold'`表示阈值探测器。
# 参数噪声通过 `set_hardware_model` 配置，然后正常运行高斯玻色采样线路采样即可。

# %%
gbs = dq.GaussianBosonSampling(nmode=6, squeezing=torch.tensor([1] * 6), unitary=torch.eye(6) + 0j)
gbs()
samples = gbs.measure(shots=100, mcmc=True)

# %% [markdown]
# `dqp.GraphGBS` 根据图的对称邻接矩阵 `adj_mat` 构建高斯玻色采样线路，每个节点对应一个模式。
# `mean_photon_num` 指定所有模式的总平均光子数，默认等于节点数。
#
# 运行线路后，`photon_number_moments()` 直接从高斯态计算光子数协方差矩阵 `photon_cov` 和均值向量 `photon_mean`。
# 在下面的六节点图中，各模式的平均光子数随图结构而变化，`photon_mean.sum()` 约为 6。
#
# 采样时，`detector` 默认为光子数分辨探测器 `'pnrd'`，也可设为阈值探测器 `'threshold'`。
# 本例的 `cutoff=2` 将每个模式的采样结果限制在 0 和 1，不影响从高斯态直接计算的光子数矩。
# 参数噪声通过 `set_hardware_model` 配置。

# %%
# 采用6个节点的图演示简单的高斯玻色采样
a = np.array(
    [
        [0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 1.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 1.0, 1.0],
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 1.0, 0.0, 0.0],
    ]
)
gbs = dqp.GraphGBS(adj_mat=a, cutoff=2)
state = gbs()
photon_cov, photon_mean = gbs.photon_number_moments()
sample = gbs.measure(shots=5000, mcmc=True)
gbs.draw()

# %%
print(sample)

# %% [markdown]
# 下面是GBS解决从11个节点中找到6个节点的稠密子图的一个案例演示。

# %%
import networkx as nx

graph_adj = np.array(
    [
        [0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0],
        [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
    ]
)
graph = nx.from_numpy_array(graph_adj)
nx.draw(graph, with_labels=True)

# %%
gbs = dqp.GraphGBS(adj_mat=graph_adj, cutoff=2)
state = gbs()
sample = gbs.measure(shots=50000, mcmc=True)

# %% [markdown]
# 下面对结果进行后选择，筛选出六个节点对应的采样结果，计算对应的图密度并从大到小排序

# %%
subgraph_sample = gbs.postselect(sample, [6])
subgraph_density = gbs.graph_density(graph, subgraph_sample[0])
key = list(subgraph_density)
print(key[0], subgraph_density[key[0]])

# %%
print(subgraph_density)

# %% [markdown]
# ### 部分Homodyne测量

# %% [markdown]
# 高斯后端还可以对几个mode做部分测量，那么剩余的量子态会根据相应的测量结果塌缩，先通过`QumodeCircuit.homodyne`添加测量操作，`wires`表示作用单条线路，`phi`对应测量角度，然后通过`QumodeCircuit.measure_homodyne`进行测量操作实现量子态坍缩。

# %%
cir = dq.QumodeCircuit(nmode=2, init_state='vac', cutoff=3, backend='gaussian')
cir.s(wires=0, r=1)
cir.s(wires=1, r=1)
cir.d(wires=0, r=1)
cir.d(wires=1, r=1)
cir.bs(wires=[0, 1], inputs=[np.pi / 4, np.pi / 4])
cir.homodyne(wires=0, phi=0)
# 线路可视化
cir.draw()

# %%
state = cir()
sample = cir.measure_homodyne(shots=1)  # 运行线路并进行一次采样
state_measured = cir.state_measured  # 得到采样后坍缩的量子态
print(sample, state_measured)

# %% [markdown]
# ### 延时线圈组成的时域复用线路

# %% [markdown]
# 在时域复用（TDM）线路中，一个时间片（time bin）是每个空间端口接收一个新脉冲模式的时间间隔。
# 模拟每推进一个时间步（step），就处理一个时间片。
# `cir.delay(wires, ntau=...)` 在指定波导上加入延时环，`ntau` 是以时间片为单位的往返延时。
# 例如 `ntau=2` 表示进入环内的光要经过两个时间步才回到耦合器，此时环内可同时容纳两个时间模式。
#
# `inputs` 设置环的控制参数，`encode=True` 允许各时间步使用不同参数。
# 默认的 `convention='bs'` 使用一个可调分束器和一个移相器。
# `'mzi'` 使用 MZI。

# %%
r = 5
nmode = 2
cir = dq.QumodeCircuit(nmode=nmode, init_state='vac', cutoff=3, backend='gaussian')
cir.s(0)
cir.s(1)
cir.bs_theta([0, 1], [3])
cir.delay(0, ntau=1, inputs=[3, 0], encode=True)
cir.delay(1, ntau=1, inputs=[3, 0], encode=True)
cir.homodyne(0)
cir.homodyne(1)
cir.draw()

# %% [markdown]
# `cir.draw(unroll=True)` 展示一个时间步的等效空间线路，包括新输入和环内模式。
# 调用 `cir()` 执行这个时间步，得到这些模式的联合态。

# %%
cir.draw(unroll=True)

# %%
state = cir()
print(state)

# %% [markdown]
# `cir.global_circuit(nstep)` 将 `nstep` 个时间步展开成一条空间线路，每个时间片都有独立的输出模式。
# 编码门在每个时间步读取自己的数据。
# 其他门默认共享可训练参数，设置 `use_deepcopy=True` 可使各步参数独立。

# %%
r = 5
nmode = 2
cir = dq.QumodeCircuit(nmode=nmode, init_state='vac', cutoff=3, backend='gaussian')
cir.s(0)
cir.s(1)
cir.bs_theta([0, 1], [3])
cir.delay(0, ntau=1, inputs=[3, 0], encode=True)
cir.delay(1, ntau=1, inputs=[3, 0], encode=True)
cir.homodyne(0)
cir.homodyne(1)

# %%
cir_global = cir.global_circuit(nstep=3, use_deepcopy=True)
cir_global.draw(unroll=True)  # draw global circuit

# %%
print(cir_global.ndata)

# %% [markdown]
# 对设置了 `encode=True` 的门，按时间步顺序传入展开线路的控制参数。

# %%
data = torch.tensor([0] * cir_global.ndata)
state = cir_global(data=data)
cir_global.draw(unroll=True)  # draw global circuit

# %% [markdown]
# ### 电极加载精度与回环损耗
#
# 延时 MZI 使用 `encode=True` 时，每拍传入两个角 `[theta, phi]`，单位均为弧度。
# 下面用 8 bit 线性 DAC 加载两个电极，循环输入三拍波形，读取第 0、4、7 拍的联合态。
# 全局标定量程为 $0$ 到 $2\pi$，另把 `theta` 的量程设为 $0$ 到 $\pi$，位移幅度 `r` 按自身单位使用固定步长 0.1。
# 两个电极都有 256 个码，`theta` 和 `phi` 的步长分别为 $\pi/256$ 和 $2\pi/256$。
#
# 首拍 `phi=0.13` 取码 5，加载约 0.12272 rad。
# 第二拍的负值饱和到码 0，最高码 255 比量程上界低一个步长。
# `loop_loss(t=0.78)` 使返回圈内的光在每次经过圈内所有器件后保留 78% 的功率，透射率在线路输入之外单独标定。

# %%
import math

import deepquantum.photonic as dqp
import torch

cir_drive = dqp.QumodeCircuit(1, 'vac', backend='gaussian')
cir_drive.d(0, r=0.3, theta=0.0)
cir_drive.delay(0, ntau=4, convention='mzi', encode=True)
bits = 8
model = dqp.HardwareModel().quantize(bits=bits, full_scale=(0, math.tau))
model.d(0).r.quantize(step=0.1)
delay = model.delay(0, index=0)
delay.theta.quantize(bits=bits, full_scale=(0, math.pi))
delay.loop_loss(t=0.78)
cir_drive.set_hardware_model(model)
cir_drive.double()

phi = torch.tensor([0.13, -0.32, 0.27], dtype=torch.double)
wave = torch.stack([torch.full_like(phi, 0.7), phi], dim=-1)
cov_drive, mean_drive = cir_drive.tdm_substate([0, 4, 7], data=wave)

# %% [markdown]
# `tdm_substate(time_steps, wires=None, data=None, window=None)` 读取指定时间片和空间端口的联合输出态。
# 普通线路在 Gaussian 后端返回 `[cov, mean]`，在 Bargmann 后端返回表示约化密度算符的 `BargmannState`。
# 默认按给定的时间片顺序、再按 `wires` 顺序排列输出，例如 `time_steps=[3, 1], wires=[1, 0]` 的前两个模式分别是时间片 3 的端口 1 和 0。
# 时间片编号从 0 开始且不能重复。
# 切片必须有终点，步长为正。
#
# 设置 `window` 时返回迭代器，`time_steps` 按升序指定窗口结束的时间片。
# 例如 `time_steps=slice(4), window=2` 依次返回时间片 `[0]`、`[0, 1]`、`[1, 2]`、`[2, 3]` 的联合态。
# 迭代保留跨时间片的相关性，读出不改变后续环内态。
# 只关心最近几个时间片时，可以逐个处理窗口。
# 对于非高斯 Bargmann 态，辅助变量数或指数项数仍可能随步数增长。
#
# 与 `global_circuit` 一样，这个读出从真空开始，每个时间步都应用声明的输入光源。
# 需要接续条件态时，使用下文的 `cir(memory=...)`。
# `data` 的形状为 `(ntimes, ndata)` 或 `(batch, ntimes, ndata)`，第 `t` 步读取时间轴上索引为 `t % ntimes` 的数据。
# 下面的 Gaussian 示例中，窗口填满后，`cov_window[0, 0, 1]` 给出相邻两个时间片的 x 分量协方差。
# 配置正交基模后，联合读出和每个窗口都返回 `SubmodeResult`，保留各条所选线路的全部基模。
# 调用 `to_joint()` 得到按时间片、空间线路、基模编号排列的联合态。
#

# %%
cir_stream = dq.QumodeCircuit(1, 'vac', backend='gaussian')
cir_stream.s(0, r=0.2)
cir_stream.delay(0, ntau=2, inputs=[0.4, 0.1])
cir_stream.double()

with torch.no_grad():
    for step, (cov_window, mean_window) in enumerate(cir_stream.tdm_substate(slice(4), window=2)):
        print(step, cov_window.shape, mean_window.shape)
        # 第一步为 (1, 2, 2)、(1, 2, 1)，之后为 (1, 4, 4)、(1, 4, 1)

cir_stream.set_hardware_model(dqp.HardwareModel().s(0).submodes(relative_r=[1.0, 0.4]))
result = cir_stream.tdm_substate([2, 0], wires=[0])
cov, mean = result.to_joint()
print(result.partition, cov.shape)  # ((0,), (1,)), (1, 8, 8)
# 每个 x 或 p 分量的四个模式依次是时间片 2 的基模 0、1，再是时间片 0 的基模 0、1

# %% [markdown]
# 每个时间步都要对所有空间输出做 Homodyne 测量时，可以使用 `dq.QumodeCircuitTDM`。
# 它自动将测量后的状态用于下一步，并用 `nstep` 指定演化的时间步数。
# Gaussian 和 Bargmann 线路用 `tdm_memory(full_state)` 从完整态提取按下一拍顺序排列的环内态。
# 带正交基模时，传入完整的 `SubmodeResult`，返回态按环内位置、再按基模排列。
# 显式传 `memory=` 时，每拍都重新制备空间输入，注册光源也逐拍注入。
# 无注册光源且从默认初态启动时，非真空空间初态只在首拍注入。

# %%
r = 5
nmode = 2
cir = dq.QumodeCircuitTDM(nmode=nmode, init_state='vac', cutoff=3)
cir.s(0)
cir.s(1)
cir.bs_theta([0, 1], [3])
cir.delay(0, ntau=1, inputs=[3, 0])
cir.delay(1, ntau=1, inputs=[3, 0])
cir.homodyne(0)
cir.homodyne(1)
cir.draw()

# %% [markdown]
# 通过`cir.samples`查看测量结果

# %%
full_state = cir(nstep=3)
print(cir.samples)
memory = cir.tdm_memory(full_state)
full_state = cir(nstep=1, memory=memory)
print(cir.samples)

# %% [markdown]
# 通过控制`encode=True`可以实现对不同时刻编码不同角度，从而制备不同的纠缠态，下面是EPR态的例子，第一次测量设置延时线圈参数为
# $[\pi/2, \pi/2]$，第二次测量设置为$[\pi/4, 0]$，然后周期性重复角度测量可以得到纠缠的EPR态。

# %%
r = 9
nmode = 1
cir = dq.QumodeCircuitTDM(nmode=nmode, init_state='vac', cutoff=3)
cir.s(0, r=r)
cir.delay(0, ntau=1, inputs=[np.pi / 2, np.pi / 2], encode=True)  # 参数编码
cir.homodyne_x(0)
data = torch.tensor([[np.pi / 2, np.pi / 2], [np.pi / 4, 0]]).unsqueeze(0)  # 周期性参数组合
cir(data=data, nstep=13)
print(cir.samples)

# %% [markdown]
# ## 基于Bosonic后端构建光量子线路

# %% [markdown]
# ###  Bosonic态

# %% [markdown]
# 基于Bosonic后端的光量子线路演化的量子态不再是高斯态，而是非高斯态，它对应的Wigner函数可以写成多个高斯函数的线性叠加。
# $$ W(\xi) = \sum c_m G_{\mu_m, \Sigma_m}(\xi)$$
# 其中
# $$G_{\boldsymbol{\mu},\boldsymbol{\Sigma}}(\boldsymbol{\xi})\equiv\frac{\exp\left[-\frac{1}{2}(\boldsymbol{\xi}-\boldsymbol{\mu})^T\boldsymbol{\Sigma}^{-1}(\boldsymbol{\xi}-\boldsymbol{\mu})\right]}{\sqrt{\det(2\pi\boldsymbol{\Sigma})}}$$
# $c_m$ 满足归一化条件，$\sum c_m = 1$。
#
# 我们用一组协方差矩阵、位移矢量和权重来描述这样的非高斯态，这里我们称这种非高斯态为Bosonic态。
#
# 和高斯态类似，通过Homodyne测量可以得到正交分量，设定测量角度为0或 $\pi/2$ 得到的物理量是正交分量X或P的值，它们对应的分布满足边缘分布。

# %% [markdown]
# 1. `BosonicState`
#
# `BosonicState`作为Bosonic后端的一个类用来描述Bosonic量子态，它的`state`参数可以有两种输入，`'vac'`对应着真空态，[cov, mean, weight] 对应自定义的Bosonic态。
# `nmode` 参数对应着这个态的模式数，它应该和输入的`state`维度匹配。
# `cutoff` 参数对应着光子截断数。
#
# 通过`BosonicState.cov`、`BosonicState.mean`、`BosonicState.weight`可以得到对应的协方差矩阵、位移矢量和权重。
#
# 用 `BosonicState.wigner(wire=0)` 计算指定模式的 Wigner 函数。
# `xrange` 和 `prange` 分别指定 $x$ 和 $p$ 的取值范围，整数表示以零为中心的对称区间。
# `npoints` 为整数时，两个方向使用相同的采样点数。
#
# `BosonicState.marginal(wire=0, phi=phi)` 计算 $\hat{x}\cos(\phi) + \hat{p}\sin(\phi)$ 的边缘分布。
# 用 `xrange` 指定该正交分量的取值范围，用 `npoints` 指定采样点数。
# 这两个方法默认绘图，设置 `plot=False` 时只返回数值。

# %%
bosonic_state_1 = dq.BosonicState(state='vac', nmode=2)
bosonic_state_2 = dq.BosonicState(
    state=[torch.eye(4).expand(2, 4, 4), torch.zeros(4).expand(2, 4) + 0j, torch.ones(2) / 2 + 0j], nmode=2
)
print('state_1_cov_mean', bosonic_state_1.cov, bosonic_state_1.mean, bosonic_state_1.weight)
print('state_2_cov_mean', bosonic_state_2.cov, bosonic_state_2.mean, bosonic_state_2.weight)

# %%
xrange = 5
prange = 5
npoints = 100
wigner = bosonic_state_1.wigner(wire=0, xrange=xrange, prange=prange, npoints=npoints)  # Wigner函数可视化
marginal = bosonic_state_1.marginal(wire=0, xrange=xrange)  # 边缘分布p(x)可视化

# %% [markdown]
# #### 猫态和GKP态

# %% [markdown]
# 猫态和GKP态作为常见的Bosonic态，可以通过`CatState`和`GKPStateBosonic`来实现。
#
# 猫态定义为两个相干态的线性叠加：
# $$|k^{\alpha}\rangle_{\mathrm{cat}}=\sqrt{\mathcal{N}}\left(|\alpha\rangle+e^{i\pi k}|-{\alpha}\rangle\right)$$
# 这里$|\alpha\rangle$表示相干态，$k$ 是相位因子，$\mathcal{N}$ 是归一化因子。
# $$\mathcal{N}=\frac{1}{2\left(1+e^{-|\alpha|^{2}}\cos(\pi k)\right)}$$
# 猫态的参数说明：
# `r`表示相干态的对应的位移大小，`theta`表示相干态的对应的位移角度，`p`决定叠加系数是+1(`p=0`)还是-1(`p=1`)，`cutoff`表示Fock态空间的截断数。
#
# 方形晶格形状的GKP态由一组狄拉克 $\delta$ 函数决定，用坐标本征态的表示如下
# $$\left|k\right\rangle_{\mathrm{gkp}}=\sum_{s=-\infty}^\infty\left|\sqrt{\pi\hbar}(2s+k)\right\rangle_q,k=\{0,1\}$$
# 采用GKP态编码量子比特，一般的量子态可以表示成
# $$|\psi\rangle=\cos\frac{\theta}{2}|0\rangle_{\mathrm{gkp}}+e^{-i\phi}\sin\frac{\theta}{2}|1\rangle_{\mathrm{gkp}}$$
# 但是在实际模拟中一般会考虑有限能量的GKP态，即作用一个Fock阻尼算符 $\hat{E}(\epsilon)$，
# $$\hat{E}(\epsilon) = e^{-\epsilon \hat{n}}$$
# 此时的GKP态的狄拉克 $\delta$ 函数变为一系列高斯波包，对应的包络为高斯函数。
# 阻尼算符的作用下线性叠加的每一个高斯态的平均值和协方差也会相应更新。
# $$\mu_m(\epsilon)=\frac{2e^{-\epsilon}}{1+e^{-2\epsilon}}\mu_m, \ \Sigma_m(\epsilon)=\frac{\hbar}{4\kappa^2}\frac{1-e^{-2\epsilon}}{1+e^{-2\epsilon}}\mathbb{1}$$
#
# `theta` 和 `phi` 是 Bloch 球上的两个角度，`epsilon` 控制有限能量阻尼，默认为 0.05。
#
# 对于 qunaught 态和角度固定的 GKP 态，Bosonic 后端保留归一化前权重绝对值大于 `amp_cutoff` 的高斯分量。
#
# 如果 `theta` 或 `phi` 需要梯度，GKP 态改用阻尼包络筛选，保留权重为零但角度导数可能非零的分量。
# 这会改变前向计算保留的分量，截断较宽松时结果可能有明显差异。
# 用有限差分检查梯度时，扰动前后应保持相同的角度参数参与求导。
#
# `dq.QunaughtStateBosonic(0.15)` 将阻尼设为 0.15，无需指定逻辑态角度。
#
# GKP 态和 qunaught 态都按构造时 `epsilon` 的精度选取默认阈值，单精度为 `1e-9`，双精度为 `1e-12`。
# 传入 Python 浮点数时，使用 PyTorch 的默认浮点精度。
#
# 单精度下，`epsilon=0.05` 的逻辑零态在默认阈值下保留 831 个高斯分量，角度需要梯度时保留 1,649 个。
# 增大 `amp_cutoff` 可降低计算开销，但截断过粗可能导致平均光子数或方差为负。
# 下面的示例将 Wigner 函数的网格缩小到 101 × 101，保留默认的态制备精度。
#
# `cutoff` 指定 Fock 读出的截断维度。

# %%
# 猫态实例化
cat = dq.CatState(r=1, theta=0)
wigner = cat.wigner(wire=0, xrange=5, prange=5, npoints=100)  # Wigner函数可视化
marginal = cat.marginal(wire=0, xrange=5)  # 边缘分布p(x)可视化

# %%
# GKP态实例化
gkp_0 = dq.GKPStateBosonic(theta=0.0, phi=0.0)
wigner = gkp_0.wigner(wire=0, xrange=10, prange=10, npoints=101)  # Wigner函数可视化
marginal = gkp_0.marginal(wire=0, xrange=10)  # 边缘分布p(x)可视化

# %% [markdown]
# #### 单模Fock态的Bosonic表示

# %% [markdown]
# `FockStateBosonic`可以实现单模Fock态的Bosonic表示，即通过一组协方差矩阵、位移矢量和权重表示。
# 输入参数`n`表示粒子数，`r`用来表示近似程度，`cutoff`表示Fock态空间的截断数。
# 下面是两光子Fock态的例子。

# %%
bosonic_fock2 = dq.FockStateBosonic(n=2, r=0.1)
print(bosonic_fock2.cov, bosonic_fock2.mean, bosonic_fock2.weight)

# %%
marginal = bosonic_fock2.marginal(wire=0, xrange=5, npoints=500)
wigner = bosonic_fock2.wigner(wire=0, xrange=5, prange=5, npoints=500)

# %% [markdown]
# ### Bosonic后端构建光量子线路

# %% [markdown]
# Bosonic后端构建光量子线路时要设置`backend`为`'bosonic'`，初态`init_state`设置可以为真空态`'vac'`，可以是自定义的[cov, mean, weight]，也可以通过`cir.cat()`、`cir.gkp()` 和 `cir.qunaught()` 在指定模式制备猫态、GKP 态和 qunaught 态。
#
# 在 Bosonic 和 Bargmann 线路上，`cir.gkp()` 都支持用 `label` 选择标准逻辑态，可选值为 `'0'`、`'1'`、`'+'`、`'-'`、`'+i'` 和 `'-i'`。
# 由于逻辑一态的振幅采用 $e^{-i\phi}$ 的相位约定，`label='+i'` 对应 $\theta=\pi/2$、$\phi=-\pi/2$。
#
# 指定 `label` 时不能同时传入 `theta` 或 `phi`。
# 也可以直接传入角度，例如 `cir.gkp(1, theta=0.5, phi=0.3, epsilon=0.32)`。
# 不指定标签时，每个省略的角度都会随机初始化。
#
# `wires`、`theta` 和 `phi` 可以按位置传入，`label`、`epsilon` 和截断参数必须使用关键字。
#
# Bosonic后端的量子门和高斯后端是通用的，线路中的协方差矩阵、位移矢量都遵循相同的辛变换规则，但是权重保持不变。
# Bosonic后端的输出为包含协方差矩阵、位移矢量以及权重的列表。

# %%
cir = dq.QumodeCircuit(nmode=2, init_state='vac', backend='bosonic')
cir.cat(wires=0, r=1)  # 设置猫态
cir.gkp(1, label='0', epsilon=0.32, amp_cutoff=1e-5)  # GKP 逻辑零态
cir.s(wires=0, r=1)
cir.s(wires=1, r=1)
cir.d(wires=0, r=1)
cir.d(wires=1, r=1)
cir.bs(wires=[0, 1], inputs=[np.pi / 4, np.pi / 4])
state = cir()
for i in state:
    print(i.shape)

# %% [markdown]
# ### Bosonic后端的Homodyne探测

# %% [markdown]
# `QumodeCircuit.measure_homodyne` 对指定线路的正交分量进行测量，`shots`对应测量次数，`wires` 表示指定线路。
# 此时测量指定线路得到的是一对正交分量X、P的测量值。

# %%
cir = dq.QumodeCircuit(nmode=2, init_state='vac', backend='bosonic')
cir.cat(wires=0, r=1)
state = cir()
samples = cir.measure_homodyne(wires=0, shots=100)  # 对正交分量进行测量，这里的每一条线路对应一组正交分量X、P。
print(samples.shape)

# %% [markdown]
# Bosonic后端还可以指定几个线路做部分测量，此时测量指定线路得到的是一个正交分量测量值。
# 剩余的量子态会根据相应的测量结果塌缩，先通过`QumodeCircuit.homodyne`添加测量操作，`wires`表示作用单条线路，`phi`对应测量角度，然后通过`QumodeCircuit.measure_homodyne`进行测量操作实现量子态坍缩，通过`QumodeCircuit.state_measured`可以得到测量坍缩后的量子态。

# %%
cir = dq.QumodeCircuit(nmode=2, init_state='vac', backend='bosonic')
cir.cat(wires=0, r=1)
cir.homodyne(wires=0, phi=0)
state = cir()
samples = cir.measure_homodyne(shots=100)  # 对正交分量进行测量，这里的每一条线路对应一个正交分量。
print(samples.shape)

# %%
state_measured = cir.state_measured
print(state_measured[0].shape)

# %% [markdown]
# ### Bosonic 后端的光子数统计
#
# Bosonic 后端暂不支持通过 `is_prob=True` 生成 Fock 概率表。
# 可以在线路演化后调用 `photon_number_mean_var`，直接计算每个模式的光子数均值和方差。
#
# 下面分别在三个模式上注册独立的 GKP 输入，执行 `cir()` 时才构造联合态。
# 在单精度、`epsilon=0.32` 下，默认 `amp_cutoff=1e-9` 对应 2,646,977 个联合分量，示例使用 `1e-5`，将分量数降至 388,125。
#
# 与默认截断下分别计算的单模结果相比，本例各模光子数均值和方差的最大相对偏差分别约为 0.023% 和 0.107%。
# 改变输入、线路或观测量时，应逐步收紧截断，检查结果是否收敛。

# %%
cir = dq.QumodeCircuit(3, 'vac', backend='bosonic')
for wire, label in enumerate(('+i', '+', '0')):
    cir.gkp(wire, label=label, epsilon=0.32, amp_cutoff=1e-5)
cir()
mean, variance = cir.photon_number_mean_var()
print(mean, variance)

# %% [markdown]
# #### 从 Bosonic 展开计算单个光子计数事件
#
# Bosonic 后端的前向结果是协方差、均值和权重组成的列表。
# 用 `to_bargmann()` 将这组高斯分量转换为 Bargmann 密度核，保留原有的分量与权重。
#
# 下面计算第一模测到 1 个光子、第二模测到 0 个光子的概率，并用截断密度矩阵的对角元核对。
# 单个事件只需调用 `get_prob([1, 0])`，无需展开整个密度矩阵。

# %%
cir = dq.QumodeCircuit(nmode=2, init_state='vac', cutoff=3, backend='bosonic')
cir.cat(wires=0, r=1, theta=0.0)
cir.gkp(wires=1, label='0', epsilon=0.32, amp_cutoff=1e-5)
cir.double()
kernel = dq.BosonicState(cir(), cutoff=3).to_bargmann()
counts = dq.QumodeCircuit(2, kernel, backend='bargmann')
counts()
prob = counts.get_prob([1, 0])
print(prob)
torch.testing.assert_close(prob, kernel.to_fock()[:, 1, 0, 1, 0].real)

# %% [markdown]
# ### Bosonic态的粒子数分辨探测

# %% [markdown]
# 基于单模Fock态的Bosonic表示可以实现对Bosonic态的指定线路做Fock态测量，并得到测量坍缩后的结果，这个功能通过`PhotonNumberResolvingBosonic`实现。
# 输入参数`n`表示要测量投影的Fock态的光子数，`r`表示近似程度，`nmode`表示模式数， `wires`表示要指定测量的线路。
# `cutoff`表示Fock态空间的截断数。
# 在前向计算中输入Bosonic态可以实现测量坍缩。

# %% [markdown]
# 这里先构建一个两模的Bosonic态

# %%
cir = dq.QumodeCircuit(nmode=2, init_state='vac', backend='bosonic')
cir.s(1, 1)  # squeezing vac state
cir.s2([0, 1], r=0.1)  # SPDC operator
state = cir()
cir.draw()

# %% [markdown]
# 对第一模做粒子数分辨探测然后指定测量结果为1，可以得到测量坍缩的结果

# %%
prnd = dqp.PhotonNumberResolvingBosonic(n=1, r=0.05, nmode=2, wires=0)
bs_lst = dqp.qmath.align_shape(*state)  # 维度对齐
bs_lst2 = prnd(bs_lst)  # 量子态测量坍缩
bs = dq.BosonicState(bs_lst2, nmode=2)

# %%
# 可视化验证
marginal_q = bs.marginal(wire=1, xrange=5, npoints=500)
marginal_p = bs.marginal(wire=1, phi=np.pi / 2, xrange=10, npoints=500)

# %% [markdown]
# ## 基于Bargmann后端构建光量子线路
#
# Bargmann 后端用多项式乘指数的形式表示高斯态和非高斯态，前向演化返回 `dq.BargmannState`。
# 初态可以是真空态、Fock 基矢态或叠加态、`FockState`、`GaussianState`、`[cov, mean]`，也可以是已有的 `BargmannState`。
# `state.polyexp` 是 `dqp.BargmannPolyExp`，其中 `mat_a`、`vec_b`、`coeff_c` 保存表示系数，自由变量数 `nfree` 和辅助求导变量数 `naux` 由张量形状确定。
#
# `cutoff` 只设置 Fock 读出的默认截断，不截断 Bargmann 演化。
# 下面制备双模压缩真空态，再通过 `to_fock()` 获取保留 batch 轴的 Fock 振幅张量。

# %%
cir_bargmann = dq.QumodeCircuit(2, 'vac', cutoff=8, backend='bargmann')
cir_bargmann.s2([0, 1], r=0.3, theta=0.2)
cir_bargmann.double()
state_bargmann = cir_bargmann()
print(state_bargmann)
print(state_bargmann.to_fock().shape)  # (1, 8, 8)

# %% [markdown]
# ### 格点态的制备和相空间读出
#
# `dq.GKPStateBargmann(theta=0., phi=0., epsilon=0.32)` 和 `dq.QunaughtStateBargmann(0.15)` 分别构造单模 GKP 逻辑零态和 qunaught 态。
#
# Bargmann 后端用 `env_cutoff` 筛选各格点相对于同一组中最高峰的阻尼包络，默认为 1e-4。
#
# 当 `state.polyexp.log_scale` 存在时，每项系数还包含对应的指数因子，传递完整的态或 `polyexp` 可以保留这些因子。
#
# 下面在真空输入上逐个指定模式，再计算模式 0 的 Wigner 函数和模式 1 的动量概率密度。

# %%
grid_cir = dq.QumodeCircuit(2, 'vac', backend='bargmann')
grid_cir.gkp(0, label='0', epsilon=0.32, env_cutoff=1e-4)
grid_cir.qunaught(1, epsilon=0.15)
grid_state = grid_cir()
grid_wigner = grid_state.wigner(0, npoints=81, plot=False, normalize=False)
grid_momentum = grid_state.marginal(1, phi=np.pi / 2, npoints=201, plot=False)

# %% [markdown]
# ### PNR 后选择与继续演化
#
# `post_select(wires, photons)` 使用最近一次前向演化的末态，返回条件态和事件概率，不改变线路保存的末态。
# `photons` 按 `wires` 的顺序给出各被测模式的光子数，单个模式也可以直接传入整数。
# `normalize=True` 为默认值，`return_info=True` 只增加诊断信息，不改变条件态的类型。
# `measure(with_state=True)` 和 `post_select` 返回相同类型的条件态。
# Fock 后端（`basis=False`）返回密度矩阵 `FockState`，Gaussian 和 Bargmann 后端返回可以继续演化的 `BargmannState`。
# 需要 Fock 张量时，调用条件态的 `to_fock(cutoff)`。
# 只关心一个完整的 PNR 或阈值记录时，直接用 `cir.get_prob(pattern)`。
#
# 下面在原模式 0 探测到一个光子，保留原模式 1。
# 返回态的模式从 0 重新编号，`remaining_wires` 记录它对应的原模式。

# %%
heralded_bargmann, probability_bargmann, info_bargmann = cir_bargmann.post_select(wires=0, photons=1, return_info=True)
print(probability_bargmann)  # 约 0.0777
print(heralded_bargmann.norm())  # (1,) 中的值为 1
print(info_bargmann['remaining_wires'])  # (1,)

# %% [markdown]
# 使用 `normalize=False` 可保留未归一化条件态，连续后选择时返回的事件权重包含前面各次事件的权重。
# Gaussian 和 Bargmann 的事件概率不依赖输出 `cutoff`，有限截断的读出张量仍可能缺少高光子数部分，不能据此重新解释事件概率。
#
# 在 Bargmann 后端，光损耗作用于密度算符的解析核。
# 下面用 `to_dm()` 构造条件纯态的密度算符，在 Bargmann 中完成位移和损耗演化，再用 `to_fock(8)` 读取 Fock 密度矩阵。

# %%
cir_bargmann_readout = dq.QumodeCircuit(1, heralded_bargmann.to_dm(), backend='bargmann')
cir_bargmann_readout.d(0, r=0.1, theta=0.2)
cir_bargmann_readout.loss_t(0, 0.8)
cir_bargmann_readout.double()
state_bargmann_readout = cir_bargmann_readout()
rho_bargmann = state_bargmann_readout.to_fock(8)
print(rho_bargmann.shape)  # (1, 8, 8)
print(rho_bargmann.diagonal(dim1=-2, dim2=-1).real.sum(-1))  # 截断内的迹，接近 1

# %% [markdown]
# ### 阈值后选择与低阶矩
#
# `post_select(wires, photons, detector='threshold')` 按未点击（0）或点击（1，至少一个光子）进行条件读出。
# `detector=None` 沿用最近一次 `forward` 为输出选定的探测器，显式传入的探测器只用于本次后选择。
# 探测器命名统一使用 `pnrd`、`threshold` 和 `click`，其中 `click` 表示多路阈值探测器的点击计数，当前尚不支持它的后选择。
# 参数顺序是 `wires, photons, keep, detector`，其余选项使用关键字指定。
# 阈值条件态由密度算符描述。
# Gaussian 和 Bargmann 后端都保留解析密度核，可直接计算条件态的矩。
# Bargmann 用部分迹减去真空投影表示点击，每个点击最多将表示项数加倍。
# 低概率事件容易受到相减误差影响，建议在演化前使用 `cir.double()`，并检查数值精度。
#
# 线路的 `quadrature_mean()` 和 `quadrature_moments()` 在省略 `wires` 和 `phi` 时按已注册 Homodyne 的线路顺序和角度读出。
#
# 传入任一参数即可单独指定本次读出，例如 `cir.quadrature_moments(wires=cir.wires)` 按 xxpp 顺序返回完整的 `(cov, mean)`，并保留 batch 轴。
# 这些矩描述原有非高斯态，不将其转换成高斯态。
# `quadrature_mean(wires=None, phi=None)` 读取指定角度的正交分量均值，`photon_number_mean_var(wires=None)` 读取各模光子数均值和方差。
# Bargmann 线路和返回的 `BargmannState` 都支持这三个方法，默认按态的权重归一化，不依赖 Fock cutoff。
# `quadrature_mean` 返回 `(batch, K, 1)`，`photon_number_mean_var` 的两项均为 `(batch, K)`，其中 `K` 是选中模式数。
# Fock 的均值读出默认保留截断态权重，光子数方差按二阶原始矩减去一阶原始矩的平方计算。
# `quadrature_mean` 和 `quadrature_moments` 都可通过 `normalize=True` 读取归一化矩，通过 `normalize=False` 保留态的权重。
# Fock 读出使用有限 cutoff 内保留的态，归一化不会补回截断之外的贡献。
#

# %%
clicked_bargmann, click_probability = cir_bargmann.post_select(0, 1, detector='threshold')
cov_clicked, mean_clicked = clicked_bargmann.quadrature_moments()
photon_mean_clicked, photon_var_clicked = clicked_bargmann.photon_number_mean_var()
print(click_probability)  # 约 0.0849
print(clicked_bargmann.den_mat)  # True
print(cov_clicked.shape, mean_clicked.shape)  # (1, 2, 2), (1, 2, 1)
print(photon_mean_clicked, photon_var_clicked)  # 约 1.0927 和 0.1013

cov_bargmann, mean_bargmann = cir_bargmann.quadrature_moments()
x_bargmann = cir_bargmann.quadrature_mean(wires=1, phi=0.0)
print(cov_bargmann.shape, mean_bargmann.shape, x_bargmann.shape)  # (1, 4, 4), (1, 4, 1), (1, 1, 1)

# %% [markdown]
# `quadrature_moments(wires=None, centered=True, normalize=True)` 将中心化和归一化分开控制。
# 归一化决定分母：将态的迹或范数平方作为权重 `w`，除以它得到条件平均。
# 中心化决定是否去掉均值贡献：对于归一化矩，协方差 `cov` 等于未中心化二阶矩减去 `mean @ mean.mT`。
# `centered` 只影响第一个返回量，第二个返回量始终保留一阶矩信息。
#
# 默认返回 `(cov, mean)`。
# 仅关闭中心化时返回 `(cov + mean @ mean.mT, mean)`。
# 关闭归一化时，两项保留权重 `w`，所以仅设置 `normalize=False` 得到的是加权协方差和加权均值。
# 同时设置 `centered=False, normalize=False` 才得到加权原始矩，可对不同事件直接求和，再统一归一化和中心化。
# 例如重复同一个实验 1000 次，其中 100 次点击，点击时的条件均值为 2、条件方差为 1。
# 只统计点击样本，均值为 2、二阶矩为 5。
# 把未点击样本的贡献记为零，再对全部 1000 次平均，则分别为 0.2 和 0.5。
# 后一种读出同时保留事件频率和条件态信息，可用作带事件标记的特征，也可用于合并互斥事件。
# 合并事件时，协方差还包含事件间均值的变化：两个等概率事件的均值为 +2 和 -2、方差均为 1，总方差为 5，而加权条件方差之和只有 1。
#
# 先用 `post_select(..., normalize=False)` 保留事件权重，再读取加权原始矩。
# 这样零概率事件返回零贡献，普通归一化读出仍要求权重大于零。
# 读取这些矩不会改变条件态本身。
#

# %%
event_state, event_probability = cir_bargmann.post_select(0, 1, detector='threshold', normalize=False)
second_event, first_event = event_state.quadrature_moments(centered=False, normalize=False)
print(event_probability)  # 约 0.0849
print(second_event.shape, first_event.shape)  # (1, 2, 2)、(1, 2, 1)

records, conditional, probabilities = cir_bargmann.measure(
    8, wires=[0], detector='threshold', with_prob=True, with_state=True
)
print(records.shape, probabilities.shape)  # (1, 8, 1), (1, 8)
print(conditional.norm())  # 每次抽到的分支都已归一化

# %% [markdown]
# 当前支持相移、分束器、MZI、任意无源酉变换、单模／双模压缩、位移、二次相位门 `qp`、受控门 `cx` 和 `cz`、光损耗、OPA 和 DisplacementChannel，也支持 `HardwareModel` 中相应的控制噪声与光路损耗。
# 直接输入 Fock 态或进行光子计数后选择可以得到非高斯态，Kerr 和三次相位等非高斯门尚未实现。
# 带正交基模的 Bargmann 线路返回 `SubmodeResult`，`to_joint()` 按空间端口、再按基模排列联合 `BargmannState`。
#
# 在线路上用 `get_prob([1, 1])` 读取基模不分辨的两端符合概率。
#
# `measure(..., with_state=True)` 随机抽取逐次计数并返回对应的归一化条件态。
# 记录张量的形状为 `(batch, shots, len(wires))`，列按传入的端口顺序排列，条件态按输入、再按 shot 合并为一个 batch。
# 空间端口全部测完时，Bargmann 延时线路返回可直接用于下一拍的环内态，普通线路的剩余态为 `None`。
# Gaussian 线路经光子计数得到的条件态也用 `BargmannState` 表示，可交给 Bargmann 后端继续演化。
# `thermal()`、`single_photon()` 和原生环路逐步演化的用法见下文。
# Fock 态张量、Gaussian 和 Bargmann 线路都可在光子计数后选择时用 `keep` 指定保留端口及顺序。
# 带正交基模时，用 `submode` 选一个保留基模或用 `lo` 选其相干叠加。

# %% [markdown]
# ### 指定 Homodyne 角度的联合矩
#
# 线路 2 上的阈值探测器给出预报事件，在保留的线路 0 和 1 上同时测量 $X=x_0$ 和 $Y=x_1\cos\theta+p_1\sin\theta$。
# 给 `quadrature_moments` 传入这两条线路的角度，就得到这两个读数的协方差和均值。
#
# `powers` 的每一行给出按 `wires` 排列的指数，下面三列依次是同次读数的 $X^4$、$X^2Y^2$、$Y^4$ 的事件加权平均。
# `(0, 0)` 对应恒等算符，可以追加这一行来读取事件概率。
# 指定 `powers` 时默认求原始矩，显式传入 `centered=True` 可以读取相对于该分支均值的中心矩。
# Gaussian 线路前向运行后也使用同一接口。

# %%
herald = dq.QumodeCircuit(3, 'vac', backend='bargmann', den_mat=True)
herald.s2([0, 2], 0.22, 0.1)
herald.bs([0, 1], [0.55, 0.2])
herald.loss_t(2, 0.8)
herald.double()
herald()
branch, p_click = herald.post_select(2, 1, detector='threshold', normalize=False)

angles = [0.0, 0.63]
cov_xy, mean_xy = branch.quadrature_moments([0, 1], phi=angles)
powers = [(4, 0), (2, 2), (0, 4)]
weighted = branch.quadrature_moments([0, 1], phi=angles, powers=powers, normalize=False)
print(cov_xy.shape, mean_xy.shape)  # (1, 2, 2), (1, 2, 1)
print(weighted.shape)  # (1, 3)
print(weighted / p_click[:, None])  # 点击条件下的三个四阶矩

# %% [markdown]
# ### 从光子计数到 Homodyne 条件态
#
# 两个 MZI 串联在相同的端口上，只量化第一个的 `theta`。
# 在端口 0 探测到一个光子后，用 `keep=[2, 1]` 让原端口 2 成为新的模式 0。
# 下面在这个模式上固定仪器读数 $y=0.48$，把另一个模式送入延时环。

# %%
import deepquantum as dq
import deepquantum.photonic as dqp
import torch

pair = dq.QumodeCircuit(3, [1, 1, 0], backend='bargmann')
pair.mzi([0, 1], [0.36, 0.17])
pair.mzi([0, 1], [0.41, 0.68])
pair.d(2, 0.21, 0.5)
pair.bs([1, 2], [0.46, 0.13])
hardware = dqp.HardwareModel()
hardware.on(pair.operators[0]).theta.quantize(step=0.1)
pair.set_hardware_model(hardware)
pair.double()
pair()
branch, prob, info = pair.post_select(0, 1, keep=[2, 1], return_info=True)
print(info['remaining_wires'], prob.item())

reader = dq.QumodeCircuit(2, branch)
reader.homodyne(0, phi=-0.36)
detector = dqp.HardwareModel().homodyne(0).efficiency(0.85)
detector.homodyne(0).readout(gain=1.2, bias=0.05, noise_var=0.02)
reader.set_hardware_model(detector)
reader.double()
reader()
memory, density = reader.post_select_homodyne(samples=0.48)
print(density.item(), (prob * density).item(), memory.norm().item())

# %% [markdown]
# `prob` 是离散事件的概率，`density` 是给定该事件后读数的条件概率密度。
# 两者相乘得到联合密度 $P(n_0=1) f(y\mid n_0=1)$。
# 若第一步使用 `normalize=False`，第二步返回的密度已包含 `prob`。
#
# 下一步用同一个环内态启动连续两拍，每拍注入新制备的相干态。
# `samples` 按测量注册顺序排列，最后一维是时间，这里省略了大小为 1 的 batch 轴和端口轴。
# `densities` 的两列依次给出两拍的条件密度。

# %%
prepare = dq.QumodeCircuit(1, 'vac', backend='bargmann')
prepare.d(0, 0.28, 0.2)
prepare.double()
fresh = prepare()
feedback = dq.QumodeCircuitTDM(1, fresh, backend='bargmann')
feedback.delay(0, inputs=[0.57, 0.34])
feedback.homodyne(0, phi=0.37)
feedback.double()
records = torch.tensor([-0.1, 0.6], dtype=torch.double)
last = feedback(memory=memory, samples=records)
next_memory = feedback.tdm_memory(last)
joint_density = prob * density * feedback.densities.prod(-1)
print(feedback.densities, joint_density.item(), next_memory.norm().item())

# %% [markdown]
# ### 光源、信道与 Fock 读出
#
# `thermal(wires, nbar=...)` 在指定空间输入制备热态，需要 `den_mat=True`。
# `single_photon(wires)` 为每个选中的空间输入制备一个光子。
# `coefficients` 指定这个光子在各正交基模上的复振幅，`density_matrix` 可指定同一基底下的混合单光子。
# 光源作用于输入端。
# 若用 ket 表示线路状态，制备前所选模式须为真空。
#
# `cir.cat(0, r=0.7, theta=0.2, p=1)` 制备奇猫态，两个相干态在密度核中给出四项。
# `cir.gkp(0, label='+i', epsilon=0.3, env_cutoff=0.001)` 用有限个位置峰制备归一化的有限能量 GKP 态。
# Bargmann 的 `env_cutoff` 按每套梳状峰的相对振幅包络截断，Bosonic 的 `amp_cutoff` 作用于相空间高斯分量，两者不等价。
#
# 如果需要沿用一个已有的 Bosonic 展开，调用 `bosonic_state.to_bargmann()` 保留每个分量及其权重。
# 反向的 `state.to_bosonic()` 要求各项都是协方差为实正定矩阵的 Gaussian，允许复均值与复权重。
# 带辅助导数的光子计数条件核可以直接在 Bargmann 线路中使用。
#
# OPA 和 DisplacementChannel 使用同一 Gaussian 信道到 Bargmann 核的转换。
# 光子门和信道都可用 `op.get_superoperator()` 取得作用于 Fock 密度矩阵的局部超算符。
# 模式轴分为输出 ket、输出 bra、输入 ket、输入 bra 四组，每组按 `op.wires` 排列，每个轴长为 `op.cutoff`。
#

# %%
cir_native_source = dq.QumodeCircuit(2, 'vac', backend='bargmann', den_mat=True, cutoff=6)
cir_native_source.thermal(0, nbar=0.1)
cir_native_source.single_photon(1)
cir_native_source.opa(0, r=0.3, theta=0.2, loss=0.5, convention='db')
cir_native_source.d_channel(1, amplitude=0.2, phase=0.1, t=0.9)
cir_native_source.double()
source_output = cir_native_source()
print(source_output.norm())  # tensor([1.], dtype=torch.float64)
print(source_output.to_fock().shape)  # (1, 6, 6, 6, 6)

# %% [markdown]
# ### 逐步演化并回送条件态
#
# 对带延时环的 `QumodeCircuit`，第一次调用 `cir()` 时环内为真空。
# 要从指定环内态继续，调用 `cir(memory=memory)`。
# 每个时间步的空间输入由 `init_state` 和声明的光源独立准备。
# `memory` 只含环内模式，与覆盖初态的 `state` 参数互斥。
# 返回的联合态包含当前空间输出和环内模式，环内模式已经按下一时间步的顺序排列。
#
# 在 Bargmann 后端，对所有空间输出做 `post_select` 后，返回态可以直接作为下一步的 `memory`。
# Gaussian 后端接受 `[cov, mean]` 或 `GaussianState` 形式的环内态。
# 光子计数条件态通常是非高斯态，应选用 Bargmann 继续演化。
# 下面在时间片 0、1、2 分别选择光子数 1、0、1，`normalize=False` 保留到当前时间步为止的联合事件权重。
#

# %%
cir_native_loop = dq.QumodeCircuit(1, 'vac', backend='bargmann', den_mat=True, cutoff=5)
cir_native_loop.thermal(0, nbar=0.02)
cir_native_loop.opa(0, r=0.3, theta=0.0, loss=0.2, convention='db')
cir_native_loop.delay(0, ntau=2, inputs=[0.4, 0.1])
cir_native_loop.double()
memory = None
for photons in [1, 0, 1]:
    joint = cir_native_loop(memory=memory)
    memory, event_weight = cir_native_loop.post_select(0, photons, normalize=False)
    print(memory.nmode, event_weight)  # 2 个环内模式和累积事件权重
print(memory.to_fock().shape)  # (1, 5, 5, 5, 5)

for window_state in cir_native_loop.tdm_substate(slice(3), window=2):
    print(window_state.nmode)  # 依次为 1、2、2，来自无条件演化

# %% [markdown]
# 阈值事件使用 `detector='threshold'`。
# Bargmann 用解析核表示阈值事件的条件密度算符，继续演化时使用 `den_mat=True`。
# 若不筛选测量结果，可用 `joint.partial_trace(cir_native_loop.tdm_output_wires(1)[0].tolist())` 迹掉当前空间输出，得到环内模式的无条件约化态。
#
# 只测部分端口时，返回态还包含未测输出。
# `return_info=True` 返回的 `remaining_wires` 按返回态的模式顺序列出它们在原联合态中的编号，可据此迹掉其余空间输出，再回送环内态。
#
#
# 要按实测结果反馈，首拍用 `measure(..., with_state=True)` 取样。
# 下面每条轨迹在首拍点击时把相移设为 $\pi/2$，其余设为零，第二拍再各测一次。
# 两次返回的条件概率相乘即这条两拍记录的联合概率。

# %%
loop = dq.QumodeCircuit(1, 'vac', backend='bargmann', den_mat=True, detector='threshold')
loop.s(0, 0.55, 0.0)
loop.ps(0, encode=True)
loop.delay(0, ntau=1, inputs=[0.65, 0.12])
loop.double()
loop(torch.zeros(1, dtype=torch.double))
first, memory, p1 = loop.measure(8, with_prob=True, with_state=True)
phase = first.reshape(-1, 1).to(torch.double) * (torch.pi / 2)
loop(phase, memory=memory)
second, memory, p2 = loop.measure(1, with_prob=True, with_state=True)
print(torch.cat([first.reshape(-1, 1), second.reshape(-1, 1)], dim=1), p1.flatten() * p2.flatten())

# %% [markdown]
# 在同一线路上给 OPA 配置两个正交基模后，单步演化返回 `SubmodeResult`。
# 计数器只报告两个基模的总光子数，`post_select` 保留与该总数相容的所有分配。
# 此例的延时环有两个时间位置，返回的 `BargmannState` 依次包含第一个位置的两个基模和第二个位置的两个基模。
# 把它整体传入下一步，即可保留这些模式之间的相关性。
#

# %%
cir_native_loop.set_hardware_model(dqp.HardwareModel().opa(0).submodes(relative_r=[1, 0.4]))
cir_native_loop.double()
cir_native_loop()
memory, p1 = cir_native_loop.post_select(0, 1, normalize=False)
cir_native_loop(memory=memory)
memory, p10 = cir_native_loop.post_select(0, 0, normalize=False)
print(memory.nmode, p1, p10)  # 4 个环内模式、P(1)、P(1, 0)
