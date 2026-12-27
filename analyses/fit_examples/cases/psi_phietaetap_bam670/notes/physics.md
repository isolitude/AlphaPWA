# `psi_phietaetap_bam670`：本 case 特有的是什么

> 通用要求见 `agent/likelihood/gen/templates/likelihood_requirements.md`。

## 1. 物理来源：BESIII BAM-00670（6 族 16 道）

对应 BESIII **BAM-00670**（*Phys. Rev. Lett.* **134**, 191901 (2025)，DOI: `10.1103/PhysRevLett.134.191901`，2025-05-13 在线发表）：基于 $(2712.4 \pm 14.3)\times 10^6$ $\psi(3686)$ 事例的 $\psi(3686) \to \phi\eta\eta'$（$\phi \to K^+K^-$）分波分析标称 6 分量解（PRL Table I、Supplemental Material Table III、Memo `phietaetap_Memo_V15.pdf` Tables 4–9）。

末态四粒子均为赝标介子（`Kp, Km, Eta, Etap`，布局 `x,y,z,E`）：
- $M_{\psi(3686)} = 3.68610\text{ GeV}$ ($1^{--}$)
- $m_{K^\pm} = 0.493677\text{ GeV}$，$m_\eta = 0.547862\text{ GeV}$，$m_{\eta'} = 0.95778\text{ GeV}$
- 窄中间态 $\phi(1020) \to K^+K^-$ ($1^{--},\ l=1$)：$m_\phi = 1.019461\text{ GeV}$，$\Gamma_\phi = 0.004249\text{ GeV}$（全部 6 族共用固定辅助传播子 `aux_propagator`）

| 族 | 过程 | $J^{PC}$ | 级联拓扑 / 分波 | 道数 | 传播子与初值 $(m,\Gamma)$ [GeV] |
|---|---|---|---|---|---|
| `phi_2170_etap` | $\psi(3686)\to\phi(2170)\eta',\ \phi(2170)\to\phi\eta$ | $1^{--}$ | $P\otimes P$（深度 3，含 $W^n$） | 1 | `BWR_tf_s2` ($l=1,d=0$)，$(2.162, 0.100)$ 自由 |
| `x_2300_etap` | $\psi(3686)\to X(2300)\eta',\ X(2300)\to\phi\eta$ | $1^{+-}$ | $SS,SD,DS,DD$（深度 3） | 4 | `BWR_tf_s2` ($l=0,d=0$)，$(2.316, 0.089)$ 自由 |
| `phi_2170_eta` | $\psi(3686)\to\phi(2170)\eta,\ \phi(2170)\to\phi\eta'$ | $1^{--}$ | $P\otimes P$（深度 3，含 $W^n$） | 1 | `BWR_tf_s2` ($l=1,d=0$)，$(2.162, 0.100)$ 自由 |
| `h1_1900_eta` | $\psi(3686)\to h_1(1900)\eta,\ h_1(1900)\to\phi\eta'$ | $1^{+-}$ | $SS,SD,DS,DD$（深度 3） | 4 | `BW` 常数宽（阈下），$(1.911, 0.149)$ 自由 |
| `x_2300_eta` | $\psi(3686)\to X(2300)\eta,\ X(2300)\to\phi\eta'$ | $1^{+-}$ | $SS,SD,DS,DD$（深度 3） | 4 | `BWR_tf_s2` ($l=0,d=0$)，$(2.316, 0.089)$ 自由 |
| `phsp` | $\psi(3686)\to\phi f_0(\mathrm{NR}),\ f_0\to\eta\eta'$ | $0^{++}$ | $S(0,1), D(2,1)$（深度 2） | 2 | `none`（非共振常数 $1$） |

合计 **16 道、16 个独立复耦合**（32 个实参）+ 5 族共振 $(m,\Gamma)$（10 个自由实参）+ 6 族固定 $\phi(1020)$ 辅助传播子（12 个冻结实参）= 54 个参数，其中 **42 个自由参数**。

## 2. 对称性、级联结构与无 `tie` 规则

- **$\eta$ 与 $\eta'$ 可分辨**：$m_\eta = 0.547862 \neq m_{\eta'} = 0.95778\text{ GeV}$，因此 $\phi(2170)\eta'$ 与 $\phi(2170)\eta$、$X(2300)\eta'$ 与 $X(2300)\eta$ 是彼此独立的过程（论文 PRL Table I 也独立给出各自的乘积分支比），**不使用** `tie` 耦合绑定。
- **$K^+\leftrightarrow K^-$ 反对称**：全部 16 道底层的 $\phi(1^{--}) \to K^+K^-$（$l=1$）分析器 $\tilde t^{(1)}_\nu(\phi, K^+, K^-)$ 在 $K^+ \leftrightarrow K^-$ 交换下天然反对称（$C=-1$）。
- **深度 3 级联与多 $(l,s)$ 内层节点**：
  - `psi_phietaetap_v_{etap,eta}`（$1^{--}$）：顶层与内层均为 $(1,1)$，且两个节点均满足 Chung $n = (J_b+J_c+l-J_a)\bmod 2 = 1$；协变道函数内层 $\epsilon$ 缩并本节点母粒子 $p_{R_V}$，`helicity_cascade` 开启 `wn = true`，两表象标定残差为 `1.09e-13` / `1.76e-13`。
  - `psi_phietaetap_h1_{etap,eta}`（$1^{+-}$）：顶层与内层均允许 $l\in\{0,2\}$，展开为 $SS, SD, DS, DD$ 四条独立道（对应 Zou–Bugg Eqs. (47)–(50) 与 GPUPWA 独立复耦合 $\Lambda_i$）。在 `tf-pwa` 中通过 4 条带显式 `l_list` 与 `bw_l: 0` 的衰变链配合 `constrains.var_equal` 绑定同一共振的 `(mass, width)` 精确复现。
- **`s` 配对**：`s[0] = (Kp+Km)^2`（$\phi$，同时作为 `BWR_tf_s2` 的 `s2`），`s[1] = (Kp+Km+Eta)^2`（`phi_2170_etap`, `x_2300_etap`），`s[2] = (Kp+Km+Etap)^2`（`phi_2170_eta`, `h1_1900_eta`, `x_2300_eta`）。

## 3. 传播子与势垒半径口径

- **跑动宽度 `BWR_tf_s2`（$d=0$）**：对应论文 Memo Eqs. (11)–(12)（以标准 $-i\sqrt{s}\Gamma(s)$ 符号约定与 Memo Eq. (20) 一致）：
  $$BW(s) = \frac{1}{m_0^2 - s - i m_0 \Gamma_0 (m_0/\sqrt{s})(q(s, \sqrt{s_\phi}, m_2)/q(m_0^2, m_\phi, m_2))^{2l+1}}$$
  因 $\phi\to K^+K^-$ 为中间态，`q(s)` 必须采用逐事例的 $\sqrt{s_\phi} = m(K^+K^-)$（与原生 `tf-pwa` 的 `cal_angle` 一致），故使用 `BWR_tf_s2`；`phi(2170)` 取 $l=1$，$X(2300)$ 取最低分波 $l=l_{\min}=0$（`tf-pwa` 中设 `bw_l: 0`）。
- **阈下共振 $h_1(1900)\to\phi\eta'$**：$m_0 = 1.911\text{ GeV} < m_\phi + m_{\eta'} = 1.977241\text{ GeV}$，标称质量低于 $\phi\eta'$ 阈值 $66.2\text{ MeV}$，$q_0^2(m_0^2) < 0$；故采用常数宽相对论 Breit-Wigner `BW`（$1/(m_0^2 - s - i m_0 \Gamma_0)$），在全相空间及参数扰动下光滑有限。
- **势垒半径 $R$**：
  - 论文标称解（Memo Sec. 6.1）取 $Q_0 = \sqrt{0.22/3} \approx 0.270801\text{ GeV}/c$，对应 $R_{\text{paper}} = 0.197321/Q_0 \approx 0.7287\text{ fm}$（PRL 正文记为 $0.7\text{ fm}$），`decay_d = 3.692744729379982 GeV^-1`；独立公式验证见 `tfpwa/config_paper_r073.yml` 与 `tfpwa/check_paper_formula_r073.py`。
  - AlphaPWA 张量内核固定 $R = 1.0\text{ fm}$（$Q_0 = 0.197321\text{ GeV}/c$，`decay_d = 5.067884310336964 GeV^-1`，恰与 PRL p. 7 势垒半径系统误差检验的 $1.0\text{ fm}$ 一致）；三方对拍见 `tfpwa/config.yml` 与 `tfpwa/check_tfpwa_parity.py`。
- **与论文的已知差异**：
  1. **自由参数与共振参数共享/线形细节**：论文单拟合将 $\phi(2170)$ 与 $h_1(1900)$ 的质量宽度固定在 PDG/BESIII 值，并在 $\phi\eta$ 与 $\phi\eta'$ 两衰变道间共享扫描同一对 $X(2300)$ 的 $(M,\Gamma)$；本 case 为完整覆盖 `BWR_tf_s2` ($l=1, l=0$) 与常数宽 `BW`（取 `tf-pwa` 标准形式 $1/(m_0^2 - s - i m_0\Gamma_0)$，论文 Memo Eq. (20) 系统误差变体记为 $i\sqrt{s}\Gamma_0$）的梯度验证，将 5 个共振族的 $(m,\Gamma)$ 全部独立放开为自由参数（共 42 个自由实参，无高斯先验罚项），窄共振 $\phi(1020)$ 保持固定；
  2. **`PHSP`（$f_0(\mathrm{NR})\to\eta\eta'$）分波道数差异**：论文 Supplemental Material Table II 给出 `PHSP` 的 $\Delta(-\ln\mathcal{L}) = 15.4,\ \Delta\mathrm{ndf} = 2$（$5.2\sigma$），即论文 GPUPWA 标称解中仅保留了最低轨道角动量 $S$ 波 `(0, 1)`（1 条道，2 个实耦合参数）；本 case 在 `psi_phietaetap_phif0` 中保持 `check_channels = true`，同时保留宇称允许的 $S(0,1)$ 与 $D(2,1)$ 两条分波道（4 个实耦合参数，全模型合计 16 道），以完整覆盖 $0^{++}$ 道表自动枚举与双表象对拍；
  3. **相空间样本与母粒子四动量**：数据为 `tf_pwa.phasespace.generate_phsp` 生成的 20,000 事例 4 体均匀相空间（无探测器效率与 2D 边带背景减除），五份 spec 均设 `psi_from = "event"` 消除 `m_psi` 数值抖动；
  4. **势垒半径口径**：缓存与基准建立在 $R=1.0\text{ fm}$ 口径下，论文标称 $R\approx 0.7287\text{ fm}$ 由独立脚本闭环验证；
  5. **无约束长迭代拟合边界说明**：由于 `data` 与 `mc` 均为均匀相空间且 5 族共振 $(m,\Gamma)$ 自由无先验，使用无约束优化器（如 `fit.py` 默认的 `Newton-CG`）跑长迭代时，需施加参数边界约束（保证 $\Gamma > 0$，且 4 个 `BWR_tf_s2` 共振族满足 $m_0 > m_\phi + m_2$，即 $\phi\eta$ 道 $m_0 > 1.567323\text{ GeV}$、$\phi\eta'$ 道 $m_0 > 1.977241\text{ GeV}$；注意 `phi_2170_eta` 初值 `2.162 GeV` 距阈值仅 `185 MeV`）或固定/先验约束共振态质量宽度，以防出现非物理负宽度或越过两体阈值导致 `q02 = 0` 除零产生 `NaN`。
