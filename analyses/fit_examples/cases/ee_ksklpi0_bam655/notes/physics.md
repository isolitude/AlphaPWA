# `ee_ksklpi0_bam655`：本 case 特有的是什么

> 通用要求见 `agent/likelihood/gen/templates/likelihood_requirements.md`。

## 1. 物理来源：5 族 8 道

对应 BESIII BAM-00655（JHEP 01 (2024) 180）$e^+e^- \to K_S^0 K_L^0 \pi^0$ 在 $\sqrt{s} = 2.396\text{ GeV}$ 处的标称 5 共振态解（Memo Table 11 / JHEP Tables 2–3）：

| 族 | 过程 | $J^{P(C)}$ | 道数 | 独立复耦合 | 传播子参数 |
|---|---|---|---|---|---|
| `phi_1020` | $e^+e^- \to \phi(1020)\pi^0 \to (K_S K_L)\pi^0$ | $1^{--}$ | 1 | 1 | $m=1.019,\ \Gamma=0.0042$（固定） |
| `phi_1680` | $e^+e^- \to \phi(1680)\pi^0 \to (K_S K_L)\pi^0$ | $1^{--}$ | 1 | 1 | $m=1.680,\ \Gamma=0.150$（自由） |
| `kst_892` | $e^+e^- \to K^*(892)^0\bar{K}^0+\text{c.c.}$ | $1^-$ | 2 | 1 | $m=0.8955,\ \Gamma=0.0473$（自由） |
| `k2_1430` | $e^+e^- \to K_2^*(1430)^0\bar{K}^0+\text{c.c.}$ | $2^+$ | 2 | 1 | $m=1.4324,\ \Gamma=0.109$（自由） |
| `kst_1680` | $e^+e^- \to K^*(1680)^0\bar{K}^0+\text{c.c.}$ | $1^-$ | 2 | 1 | $m=1.718,\ \Gamma=0.322$（自由） |

合计 8 道、5 个独立复耦合（10 个实参）+ 8 个自由传播子参数 = **18 个自由参数**。

## 2. $C$ 宇称（$C = -1$）与带符号 `tie`

初态 $e^+e^-$ 的 $C = -1$，忽略 CP 破坏时末态必须满足 $C = -1$（Memo Eq. 16）：

- **`phi_1020` / `phi_1680`**：$\phi \to [K_S, K_L]$（$l=1$）在 $K_S \leftrightarrow K_L$ 交换下天然反对称。
- **`kst_892` / `kst_1680`**：`(23)` 道在 spec 中取内层子粒子序 `kstar = ["Pi0", "Kl"]`（$l=1$），已自带 $(-1)^1 = -1$，因此使用同号共用耦合 `tie = { u_kskl_k1_23 = "u_kskl_k1_13" }`（系数 `+1`）。
- **`k2_1430`**：$l=2$ 顶点在子粒子交换下均偶对称（$(-1)^2 = +1$），为使两表象标定常数满足 $c_{13} = c_{23}$，几何张量保持正号，在耦合层通过 `tie = { u_kskl_k2_23 = { lead = "u_kskl_k2_13", sign = -1.0 } }` 施加 $g_{23} = -g_{13}$。

`s` 配对：`phi_*` 使用 `Ks + Kl`；三个 `K* / K2*` 族的 `_13` 道使用 `Ks + Pi0`、`_23` 道使用 `Kl + Pi0`。

## 3. 传播子与势垒半径口径

- 传播子全部使用 `BWR_tf` 且跑动宽度阻尼半径 `d = 0.0`，精确复现论文 JHEP Eqs. (4.7)–(4.8)：
  $$BW(s) = \frac{1}{m_0^2 - s - i m_0 \Gamma_0 (m_0/\sqrt{s})(p/p_0)^{2l+1}}$$
- **势垒半径 $R$**：AlphaPWA 张量内核 `covariant.py` 全局固定 $R = 1.0\text{ fm}$（`Q0 = 0.197321`），因此本 case 的缓存与基准建在 $R = 1.0\text{ fm}$ 口径下，并由 `tfpwa/check_tfpwa_parity.py` 与原生 `tf-pwa@dev` 三方对拍；论文正文取 $R = 0.7\text{ fm}$，独立公式核对见 `tfpwa/check_paper_formula_r07.py`。
- **自由参数与拟合边界**：论文单能量点拟合将全部共振态质量宽度固定在 PDG 值，并固定 $K^*(892)^0\bar{K}^0$ 参考波；本 case 为覆盖传播子梯度验证，仅固定窄共振 $\phi(1020)$ 的质量宽度，其余 4 族质量宽度设为自由参数且无先验罚项。在无约束优化器下跑长迭代时，需配合 `bounds`（例如 `propagators.PARAM_RANGES`）防止自由质量越过两体阈值 $m_1 + m_2$ 导致 `q02 = 0` 除零。
- **母粒子四动量口径**：`tf_pwa.phasespace.generate_phsp` 的 `m_Y` 存在约 $7.1 \times 10^{-8}\text{ GeV}$ 抖动，三份 spec 均设为 `psi_from = "event"`，按逐事例 $p_Y$ 计算。
