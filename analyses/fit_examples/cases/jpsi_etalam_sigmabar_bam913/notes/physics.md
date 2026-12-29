# `jpsi_etalam_sigmabar_bam913`：本 case 特有的是什么

> 通用要求见 `agent/likelihood/gen/templates/likelihood_requirements.md`。

## 1. 物理来源：BESIII BAM-00913（2 族 4 道，半整数自旋开外自旋）

对应 BESIII **BAM-00913**（*Phys. Rev. D*, DOI: `10.1103/njqp-5kg6`，2026-07-07 在线发表）：基于 $(10087 \pm 44)\times 10^6$ $J/\psi$ 事例的同位旋破坏重子衰变 $J/\psi \to \eta\Lambda\bar\Sigma^0 + \text{c.c.}$ 首次分波分析标称解（PRD Eqs. (1)–(4), Table II；Memo `gppi_memo_2.1.pdf` Sec. 3.5, Tables 4–5）。

初末态粒子及 PDG 质量（布局 `x,y,z,E`，键顺序 `Lam, Sigmabar, Eta`）：
- 母粒子 $J/\psi$：$J^{PC} = 1^{--}$，$M_{J/\psi} = 3.096900\text{ GeV}$，$e^+e^-$ 横向极化（`polarization = "ee_transverse"`，$m_{J/\psi} \in \{-1, +1\}$）
- 末态重子 $\Lambda$：$J^P = \frac{1}{2}^+$，$m_\Lambda = 1.115683\text{ GeV}$（开外自旋，2 槽位 $\pm\frac{1}{2}$）
- 末态反重子 $\bar\Sigma^0$：$J^P = \frac{1}{2}^-$，$m_{\bar\Sigma^0} = 1.192642\text{ GeV}$（费米子–反费米子内禀宇称相反；开外自旋，2 槽位 $\pm\frac{1}{2}$）
- 末态赝标介子 $\eta$：$J^P = 0^-$，$m_\eta = 0.547862\text{ GeV}$

相空间区间：$M(\eta\Lambda) \in [1.663545, 1.904258]\text{ GeV}$；标称解的两个 $\Lambda^*$ 共振质量均严格位于物理相空间内：

| 族 | 共振态 | $J^P$ | 顶层 $J/\psi\to\Lambda^*\bar\Sigma^0$ $(l,s)$ | 内层 $\Lambda^*\to\Lambda\eta$ $(l,s)$ | 道数 | 传播子与初值 $(m,\Gamma)$ [GeV] |
|---|---|---|---|---|---|---|
| `lam1670` | $\Lambda(1670)$ | $\frac{1}{2}^-$ | $(1, 0),\ (1, 1)$ | $(0, \frac{1}{2})$（$S$ 波） | 2 | `BW` 常数宽，$(1.6688, 0.0527)$ 自由 |
| `lam1810` | $\Lambda(1810)$ | $\frac{1}{2}^+$ | $(0, 1),\ (2, 1)$ | $(1, \frac{1}{2})$（$P$ 波） | 2 | `BW` 常数宽，$(1.8815, 0.0824)$ 自由 |

合计 **4 道、4 个独立复耦合**（8 个实参）+ 2 族自由共振 $(m,\Gamma)$（4 个自由实参）= **12 个自由实参**（无高斯先验与份额罚项；扣除全局模长与整体相位 2 个规范零方向后对应 `tf-pwa` 中 10 个可训练变量）。

## 2. 半整数自旋、`jacob_wick` 单基与外自旋投影约束

- **仅提供 `helicity_cascade` 单基（`formalism = "jacob_wick"`）**：涉及半整数自旋（$\frac{1}{2}^\pm$）与两个开外自旋重子，不提供 `cartesian` 表象，且关闭整数自旋专用的 Chung 因子（`add_covariant_term = false`）。
- **原始张量形状与展平**：`tensors/jpsi_lam1670/helicity_cascade/jpsi_lam1670_spin.npy` 与 `jpsi_lam1810_spin.npy` 原始形状均为 `(2, 20000, 3, 2, 2)`（`complex128`，外自旋轴顺序 `Jpsi[-1, 0, 1] × Lam[-0.5, 0.5] × Sigmabar[-0.5, 0.5]`，统一对齐到 `canonical_top_rest` 基）。
- **初态极化切片**：`load_data` 中对母粒子轴 `axis=2` 切取 `[0, 2]`（$m_{J/\psi} = \pm 1$），再把剩余外自旋轴展平为 `K = 2 × 2 × 2 = 8` 列（`(2, n_ch, N, 8)` dplex 布局），运行时不读 `.npy.json` sidecar。
- **两族共用同一不变质量平方 `s`**：`s = (Lam + Eta)^2`（在 `(x, y, z, E)` 布局下为 $E^2 - |\mathbf{p}|^2$）；无镜像树置换，不使用 `tie`。

## 3. 传播子、势垒半径与论文已知差异

- **常数宽相对论 Breit-Wigner**：与 PRD Eq. (4) / Memo Eq. (20) / `tf-pwa` `model: BW` 逐式一致：
  $$R(s) = \frac{1}{m_0^2 - s - i m_0 \Gamma_0}$$
- **势垒半径 $d_{\text{paper}} = 0.73\text{ fm}$**：PRD Eq. (2) / Memo Eq. (3) 指定 $d = 0.73\text{ fm}$，按 $\hbar c = 0.197321\text{ GeV}\cdot\text{fm}$ 换算为 `barrier_radius = 3.6995555465459834` $\text{GeV}^{-1}$，在 `specs/*.toml`、`tfpwa/config.yml` 与 `tfpwa/config_paper_r073.yml` 中完全统一。
- **`barrier_no_q0 = true` / `no_q0: true` 与浮动质量梯度**：
  - 论文 PRD Eq. (2) 记为 $q^l B'_l(q, q_0, d)$（对应 `tfpwa/config_paper_r073.yml` 的 `no_q0: false, barrier_factor_norm: false`）。
  - 因本 case 的 $\Lambda(1670)$ 与 $\Lambda(1810)$ 质量 $(m_0)$ 均作为自由参数参与求导，而 AlphaPWA 静态张量缓存将位垒因子预计算在盘上，故在 `specs/*.toml` 与 `tfpwa/config.yml` 中同步设 `barrier_no_q0 = true` / `no_q0: true`（在固定标称质量处与论文原式仅差逐道精确常数 $\sqrt{P_l(q_0^2 d^2)}$；在非驻点处可使 AlphaPWA 与原生 `tf-pwa` `ConfigLoader` 的完整 12 维梯度向量达到 $\sim 10^{-15}$ 机器精度一致；且因全部 4 条分波道均具独立自由复耦合 $g_c$，重参数化 $\tilde g_c = \alpha_c(m_0) g_c$ 在物理相空间内为严格双射，故即便 $(m_0, \Gamma_0)$ 浮动拟合，其全局 MLE 极小值点 $(\hat m_0, \hat\Gamma_0)$、最小 NLL 与拟合份额 $\text{FF}$ 与论文原式 `no_q0 = false` 数学上严格等价）。
- **与论文的已知差异**：
  1. **单共轭道基准与联合电荷共轭测试**：论文（PRD Sec. IV.A / Memo Sec. 3.5.2）基于 `tf-pwa` `MultiConfig` 联合拟合 $J/\psi \to \eta\Lambda\bar\Sigma^0$ 与电荷共轭道 $J/\psi \to \eta\bar\Lambda\Sigma^0$（两道分别用各自的 data 与效率接受 MC 积分计算 $-\ln\mathcal{L}_1, -\ln\mathcal{L}_2$，共享全部 10 个自由共振/分波参数，$-\ln\mathcal{L}_{\text{joint}} = -\ln\mathcal{L}_1 - \ln\mathcal{L}_2$）。为遵循单道 `likelihood.py` / `verify_impl` 契约，本 case 的 `likelihood.py` 建模单一代表道 $J/\psi \to \eta\Lambda\bar\Sigma^0$；同时已在同目录提供 1-to-1 结构对照的独立联合似然模块 `likelihood_joint_cc.py`，并在 `tfpwa/config_cc.yml` 与 `tfpwa/check_joint_cc.py`（日志 `logs/joint_cc_test.log`）中补充了完整的**联合电荷共轭端到端验证与玩具 MLE 拟合测试**：
     - 显式反费米子宇称（$\bar\Lambda\ \frac{1}{2}^-$、$\Sigma^0\ \frac{1}{2}^+$、$\bar\Lambda(1670)\ \frac{1}{2}^+$、$\bar\Lambda(1810)\ \frac{1}{2}^-$）由 `agent.tensor` 与原生 `tf-pwa` `config_cc.yml` 独立生成的张量均满足精确 C 共轭相等（`max_rel = 0.000e+00`）与 CP 反演不变（$\mathbf{p}\to -\mathbf{p}$，`max|dI/I| = 2.63e-15` / `1.11e-15`）；
     - 在非对称探测器接受度 $\epsilon_1(\xi) \neq \epsilon_2(\xi)$ 与不等样本量（$N_{D_1}\neq N_{D_2}, N_{M_1}\neq N_{M_2}$）下，AlphaPWA JAX 联合似然与原生 `tf-pwa` `MultiConfig([config.yml, config_cc.yml], total_same=True)`（`CombineFCN`，精确 10 个共享可训练变量）达到机器精度一致（`x1` 处 `|dL| = 0.000e+00`，10 维原生梯度 `vec_rel = 7.62e-15`，12 维梯度 `5.76e-15`，2 卡 JAX 分片 `grad_vec_rel = 7.69e-16`，且与错误池化单 MC 积分相比 $|\Delta L| = 0.4246$、`grad_diff = 1.63e-02`）；
     - 端到端双道联合 MLE 拟合（$N_{D_1}=2000, N_{D_2}=2200, N_{M_1}=N_{M_2}=12000$，含非对称效率）中，AlphaPWA JAX 与原生 `tf-pwa` `MultiConfig` 从同一扰动初值收敛到同一全局极小值（$|\Delta L| = 5.09\times 10^{-11}$，$\max|\Delta(m,\Gamma)| = 3.17\times 10^{-8}\text{ GeV}$，$\max|\Delta g_{\text{rel}}| = 7.46\times 10^{-7}$），Wilks 似然比 $2[L(\theta_{\text{true}}) - L(\hat\theta)] = 8.103$（$\text{ndf}=10$），拟合份额恢复误差 $\max|\Delta\text{FF}| = 0.0107$，且联合拟合对全部 4 个共振 $(m,\Gamma)$ 参数的统计不确定度均严格小于任一单道拟合；
  2. **相空间样本与无背景/效率**：数据为 `tf_pwa.phasespace.generate_phsp` 生成的 20,000 事例 3 体均匀相空间（无 $\Sigma$ 边带负权背景减除与探测器效率），两份 spec 均设 `psi_from = "event"`；
  3. **无约束长迭代拟合边界说明**：由于 `data` 与 `mc` 均为均匀相空间且两族常数宽 `BW` 的 $(m_0, \Gamma_0)$ 自由无先验，无约束优化器（如 `Newton-CG`）长迭代时需加参数边界（保证 $\Gamma_0 > 0$ 且 $m_0$ 留在物理区间附近），以防出现非物理负宽度。
