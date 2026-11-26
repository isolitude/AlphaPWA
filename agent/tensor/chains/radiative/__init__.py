r"""chain.name = "radiative" —— $\psi(2S)\to\gamma f_J\to\gamma\pi^+\pi^-$。

文档《ψ衰变到介子的分波分析协变张量形式》797–894 行。这是**辐射衰变**
的第一块基建（例 7–11 的公共底座）。

与其它所有链的**结构差别**：振幅是秩 2 的

    A = psi_mu(m1) e*_nu(m2) A^{mu nu}

多出来的 nu 轴属于**光子**。光子无质量 → 只有 $\lambda=\pm1$ 两个极化态
（没有 $\lambda=0$）→ 独立振幅数变少（文档 843 行：$f_0$ 1 个、$f_1$ 2 个、
$f_{J\ge2}$ 3 个）。

**本目录的道函数返回 `(N,4)`**，不是 `(N,4,4)`：光子轴在道函数内部就被
`radiative.contract_rank2_to_vector` 缩并掉了。这样 `emitter` / `basis` /
拟合侧的 `(n_ch, N, 3)` cache 契约**完全不用改**。

道函数只吃末态四动量（`Pip`、`Pim`），光子与 f 的四动量由它们与 psi 解出
（`_kin`），所以和别的链一样"不读树"。
"""

# 链级标记：本链的振幅是**秩 2**（多一个光子洛伦兹轴）。
# `agent/tensor/emitter.py::_refuse_radiative` 读它来拦住
# `covariant`/`helicity` cache 的生成 —— 那会把 `(N,2,4)` 静默截成
# `(N,2,3)`，形状合法而数值错。
RADIATIVE = True
