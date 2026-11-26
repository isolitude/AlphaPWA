# 链 `ex7_radiative_f2` —— psi2s → gamma + f2 ; f2 → Pip + Pim

> **本文件是生成物**，不要直接编辑。
> 事实部分由 [`gen_chain_docs.py`](gen_chain_docs.py) 从 [`analyses/tensor_examples/specs/ex7_radiative_f2.toml`](../specs/ex7_radiative_f2.toml) 自动导出；
> 叙述部分来自 [`notes/ex7_radiative.notes.md`](notes/ex7_radiative.notes.md)。
> 改完重跑：`python analyses/tensor_examples/chains/gen_chain_docs.py`

---

## 1. 拓扑（自动导出）

```text
psi2s  J=1  P=-1
├── gamma      J=1  P=-1   （末态）
├── f2         J=2  P=+1  → Pip + Pim
│  ├── Pip        J=0  P=-1   （末态）
│  ├── Pim        J=0  P=-1   （末态）
```

**深度 = 2**（最长路径上的边数）。

## 2. 粒子表（自动导出）

| 粒子 | $J$ | 宇称 | 质量 | 角色 | 允许的 $l$ |
|---|---|---|---|---|---|
| `psi2s` | 1 | -1 | 3.686 | 顶层 | 0, 2, 4 |
| `gamma` | 1 | -1 | - | 末态 | - |
| `f2` | 2 | 1 | 1.275 | 节点 | 2 |
| `Pip` | 0 | -1 | 0.13957 | 末态 | - |
| `Pim` | 0 | -1 | 0.13957 | 末态 | - |

## 3. 道表与逐节点 $(l,s)$（自动导出）

道表来源：**显式 `[[channel]]`**（3 条）。

| 道 | 顶层 $(l,s)$ | `f2` |
|---|---|---|
| `u_gf2_1` | (0,1) | (2,0) |
| `u_gf2_2` | (2,1) | (2,0) |
| `u_gf2_3` | (2,2) | (2,0) |

## 4. 计数律（自动导出）

| 节点 | 允许的 $(l,s)$ | $N$ |
|---|---|---|
| `psi2s` | (0,1)  (2,1)  (2,2)  (2,3)  (4,3) | 5 |
| `f2` | (2,0) | 1 |
| **合计** | | **5** |

✅ 非顶层节点都只有 **1 个** $(l,s)$，且深度 = 2 ≤ 2 ⇒ omega 的信息容量够用。

## 5. 表象与 `emit` 可行性（自动导出）

| 表象 | kernel | 需要手写道 | 实测 `emit` | 说明 |
|---|---|---|---|---|
| `radiative_covariant` | `covariant` | 是 | ✅ | 1 个脚本 |
| `radiative_cascade` | `helicity_cascade` | 否 | ✅ | 1 个脚本 |

（`emit` 一列是**实测**结果 —— 逐表象单独调 `emitter.emit`，不是靠文件存在推断。）

手写道（`agent/tensor/chains/radiative/`，4 条）：`u_gf0`, `u_gf2_1`, `u_gf2_2`, `u_gf2_3`

深度 = 2 ⇒ omega **可用**。

---

## 6. 叙述：做了什么、还有什么问题（手工）

### 这条链是什么

例 7 $\psi(2S)\to\gamma f_J\to\gamma\pi^+\pi^-$（Zou & Bugg 协变张量形式）。拆成两份 spec：`ex7_radiative_f0`（1 条道）、
`ex7_radiative_f2`（3 条道）。

本笔记记录已确定的几何、槽位约定与数值边界。

### 1. 结构：秩 2，光子只有 $\lambda=\pm1$

非辐射道的振幅是秩 1（$A=\psi^\mu T_\mu$）。辐射衰变是秩 2：

$$A(\lambda_\psi,\lambda_\gamma)=\varepsilon_\mu(\lambda_\psi)\,U^{\mu\nu}\,\varepsilon^*_\nu(\lambda_\gamma)$$

多出来的 $\nu$ 属于光子。光子无质量，只有 $\lambda_\gamma=\pm1$；$\psi$ 由 $e^+e^-$ 产生，只取
$\lambda_\psi=\pm1$。所以每个事例有 $2\times2=4$ 个螺旋度槽位（非辐射是 3 个）。

独立振幅数（`radiative_rank(J)`，与文档 843 行一致）：

| $\psi\to\gamma f_J$ | 独立振幅 | 宇称允许的 $(l,s)$（$L$ 全偶） |
|---|---|---|
| $f_0$ | 1 | $(0,1),(2,1)$ —— 2 条，秩 1 |
| $f_1$ | 2 | — |
| $f_2$ | 3 | $(0,1),(2,1),(2,2),(2,3),(4,3)$ —— 5 条，秩 3 |
| $f_{J\ge3}$ | 3 | 5 条，秩 3 |

$(l,s)$ 枚举**过完备**，所以 spec 里 `check_channels` 的含义与非辐射链不同；道表按协变张量写。

协变张量（`radiative.U_f0` / `U_fJ_set`，文档 851–877 行）：

$$U_{\gamma f_0}=g^{\mu\nu},\qquad
U_1=\tilde t^{(2)\mu\nu},\quad
U_2=g^{\mu\nu}p_\psi^\alpha p_\psi^\beta\tilde t^{(2)}_{\alpha\beta}B_2,\quad
U_3=q^\mu\tilde t^{(2)\nu}{}_\alpha p_\psi^\alpha B_2$$

位垒逐项不同（文档对 $f_2$、$f_4$ 分别写死）：$U_1$ 带 $B_{J-2}$，$U_2,U_3$ 带 $B_J$；$J=2$ 时
$U_1$ 不带位垒。$\tilde t^{(J)}$ 自带 $f_J\to\pi\pi$ 的 $B_J$。

### 2. 强度

两条算法逐位相同（`test_radiative.py::test_helicity_equals_covariant_intensity`，实测 6.4e-16）：

* **螺旋度**：$I=\sum_{\lambda_\psi,\lambda_\gamma=\pm1}\bigl|\sum_k g_k H_k^{\lambda_\psi\lambda_\gamma}\bigr|^2$，
  $H_k=$ `radiative.helicity_amplitudes(U, psi, q)`，形状 `(N,K,2,2)`；
* **协变**：$\psi$ 腿用横向投影 $\mathrm{diag}(1,1,0)$，光子腿用
  $-g^{(\perp\perp)}_{\mu\nu}=-g_{\mu\nu}+\frac{q_\mu K_\nu+K_\mu q_\nu}{q\cdot K}-\frac{K^2}{(q\cdot K)^2}q_\mu q_\nu$
  （$K=p_\psi-q$，`transverse_projector`）。

光子两个螺旋度**非相干**求和（光子极化未观测）；$\lambda_\psi=\pm1$ 也非相干（非极化束流）。

$\lambda_\psi=0$ 必须**按索引剔除**：它在数值上不为零，留着时平均占总强度 32%（逐事例 0.4%–91%）。

$g^{(\perp\perp)}$ 的性质：

* $\psi$ 静止系里等于 $\delta_{ij}-\hat q_i\hat q_j$（3.9e-16），只依赖光子方向，与 $|q|$、$m_f$ 无关；
* 与参考系有关，boost 后不再是这个形式。所以 $U$、$q$ 都要在 $\psi$ 静止系里给。

强度只依赖 4 个实数：光子两个横向分量 × $\psi$ 的 $x,y$ 分量
（`test_radiative.py::test_minimal_representation_is_four_real_numbers`）。

### 3. 螺旋度振幅的约定

**光子系**：`radiative.photon_frame(q)` 与螺旋度级联（`helicity_cascade.node_angles`）用同一个系，
即 $R(\alpha,\beta,0)$ 作用在实验室轴上：

$$\hat z_q=\hat q,\qquad \hat y_q=\frac{\hat z\times\hat q}{|\hat z\times\hat q|},\qquad \hat x_q=\hat y_q\times\hat q$$

`photon_pol` 和 `contract_rank2_to_vector` 都用它。两侧的螺旋度振幅因此可以**逐槽**比较。
光子系的选取不影响强度。

**槽位**：`helicity_amplitudes` 的 $\lambda_\psi$、$\lambda_\gamma$ 两轴都是 $[-1,+1]$（物理螺旋度），与级联
`LAM_SLOTS[1][::2]` 相同，按数组原序对应。`EPS_A` 的行标签 $(+1,0,-1)$ 和 `photon_pol` 的行标签
$(+1,-1)$ 是**矢量** $\varepsilon^*(\lambda)$、$\varepsilon(\lambda)$ 的标签；代码两侧都不取共轭地缩并，
$\varepsilon^*(\pm1)=-\varepsilon(\mp1)$，所以给出的振幅标签是反过来的 $[-1,+1]$。

### 4. $f_0$：一个振幅，协变 = 常数 × 级联

* 两条 LS 道角分布相同：$(2,1)/(0,1)$ 逐事例恒定，只随 $m_f$ 微变（位垒）：

  | $m_f$ | 0.98 | 1.20 | 1.50 |
  |---|---|---|---|
  | $(2,1)/(0,1)$ | 2.498313 | 2.494159 | 2.485897 |

  这就是文档"两个振幅给出相同的角分布"。

* 协变 $U_{\gamma f_0}$ = 常数 × 级联 $(0,1)$，$|c|=\sqrt3$，固定或变化 $m_{\pi\pi}$ 都成立（~4e-16）。
  两者都不带位垒，所以换算与质量无关。

### 5. $f_2$：同一个 3 维空间，基不同，换算随 $m_{\pi\pi}$ 变

**同一个空间**。逐事例，协变 $\{U_1,U_2,U_3\}$ 的螺旋度振幅与 5 条 $L$ 偶道张成同一个子空间：

| 判据 | 固定 $m_f=1.275$ | 变化 $m_{\pi\pi}$ |
|---|---|---|
| 协变 ⊆ span(5 条 $L$ 偶) | 7.8e-16 | 1.2e-15 |
| span(5 条 $L$ 偶) ⊆ 协变 | 9.1e-16 | 1.1e-15 |
| 任取 3 条 $L$ 偶都能装下协变（最差的子集） | 5.3e-15 | 3.3e-15 |
| 每条 $L$ 奇道离开协变空间 | ≥ 0.89 | ≥ 0.77 |

协变公式落在宇称允许的空间里，**没有违反宇称**。

**基不同，换算只依赖 $m_{\pi\pi}$**。取 3 条 $L$ 偶道 $C_3=\{(0,1),(2,1),(2,2)\}$，逐事例解
$H(e)=C_3(e)\,X$：

| $m_f$ | 1.000 | 1.275 | 1.600 | 2.200 | 2.800 |
|---|---|---|---|---|---|
| 同一 $m_f$、不同角度时 $X$ 的散布 | 6e-14 | 2e-14 | 2e-14 | 2e-14 | 2e-14 |
| $\mathrm{cond}(X)$ | 27.8 | 24.5 | 20.9 | 15.3 | 10.9 |
| 相对 $X(1.275)$ 的变化 | 15% | 0 | 17% | 43% | 62% |

所以：

* 固定 $m_f$ 时，常数 $5\times3$ 矩阵 $T$ 直接表出协变振幅，不需要逐事例相位（3.2e-15）；
* 变化 $m_{\pi\pi}$ 时常数 $T$ 失败（0.23）。原因是协变 $U_k$ 与 LS 道的位垒和 $\gamma_f$ 依赖不同。

**对拟合的意义**：协变三张量与 LS 道是同一个空间的两种参数化。各用**常数**耦合时，两者的
$m_{\pi\pi}$ 线形不同，是两个不同的模型。选哪一种是建模选择；拟合出的耦合不能跨参数化直接比较。

判据已验证协变张量空间与宇称允许空间等价（含旧光子系的负对照）、基变换仅依赖不变质量、固定运动学下常数转换矩阵 $T$ 成立、动态运动学下常数 $T$ 失效，以及数组顺序与道表标签序严格一致。

### 6. 级联侧 5 条道的冗余与归一化（$f_2$）

* 5 条 $L$ 偶道之间有 2 个**常数**线性关系（CG 恒等式），秩恒为 3；任取 3 条都是一组基。
* 用 5 条拟合不会多出信息：5 个复耦合只有 5 个可辨识实自由度（与 3 条相同），Fisher 矩阵有 4 个零方向。**拟合用 3 条。**
* 生产侧逐道归一化 $d_c=1/\overline{|W_c|}$ 只是重标度（不改物理、不改自由度）。$(4,3)$ 道的
  $\overline{|W|}=125.5$，其余四条 1.2–5.1；归一化把条件数普遍改善
  （`test_normalisation_is_a_diagonal_reparametrisation`）。默认取 $(0,1),(2,1),(2,2)$。

### 7. 与 tf-pwa

| 对拍 | 结果 |
|---|---|
| 级联 vs tf-pwa，5 条 LS 道逐道 | 比值逐事例恒定（≤ 2e-15）；扣除位垒后道间相对权重逐位相同 |
| 协变 vs tf-pwa，$f_0$ 强度 | 比值恒定（2.9e-16） |
| 协变 vs tf-pwa，$f_2$ 复振幅（$m_f=1.275$） | 差一个非对角常矩阵（1.6e-15） |

$f_2$ 的**强度**比在未匹配耦合下不恒定（散布 23%），因为两侧的耦合各用各的约定（协变 3 个张量各取 1，
tf-pwa 用它自己的 LS 耦合），不说明任何一侧有错。

tf-pwa 的辐射衰变用法（实测）：

* 没有"光子"概念，只认 `mass == 0`；
* 默认 `HelicityDecay` 给光子 `spins=(-1,0,1)`，$m=0$ 时 $\lambda_\gamma=0$ 槽是 NaN（$\propto1/m$）；
  对拍时只取 $\lambda_\gamma=\pm1$。`HelicityDecayReduceH0`（`gls_reduce_h0`）是去掉 $\lambda=0$ 的版本；
* 四动量要 `(T,X,Y,Z)`（本仓库 `(x,y,z,E)`），否则静默 NaN；
* `DecayChain.total` 初值随机，要 `dg.chains[0].total.set_value([1,0])`；
* 内层 `HelicityDecay` 不要写死 `ls_list`（写成宇称不允许的值时振幅全 0，不报错）。

### 8. cache 与生成脚本

| 表象 | 文件 | 形状 | 内容 |
|---|---|---|---|
| `radiative_covariant` | `radiative_rad_f{0,2}_rad_cov.npy` | $(n_{ch},N,3,3)$ float | $\psi$ 静止系里 $U_k$ 的空间块 |
| `radiative_cascade` | `radiative_rad_f{0,2}_rad_hel.npy` | $(n_{ch},N,2,2)$ complex | $W_k(e,\lambda_\psi,\lambda_\gamma)$，两轴都是 $[-1,+1]$ |

* 级联 cache 的强度：$I=\sum_{\lambda_\psi,\lambda_\gamma}|\sum_k g_kW_k|^2$。
* 协变 cache 是两个**自由**指标，不能直接对 $(\mu,\nu)$ 求和（$f_2$ 上随机耦合时比正确强度大 60%–430%，
  `basis.py::_rad_cov_intensity` 显式报错）。要先逐事例用 `EPS_A` 的 $\pm1$ 两行与 `photon_pol` 缩并成 $(N,2,2)$，再按级联 cache 的方式算。
* 一阶表象（`cartesian`/`helicity`/`omega`）对辐射 spec 一律拒绝（`_refuse_radiative_one_axis`）。
* 级联生成模板按光子在顶层排第几个子粒子选缩并轴：`[gamma, f_J]` 与 `[f_J, gamma]` 逐道只差一个
  相位（`test_radiative_cache.py::test_cascade_independent_of_daughter_order`）。缺 $f_J$ 的 $(l,s)$、
  或 $f_J$ 的子粒子不是 $J=0$ 时直接报错。

### 9. 级联内核对无质量粒子的处理

* $\gamma_d=\sqrt{1+q^2/m_d^2}$ 在 $m=0$ 时发散。`omega.gamma_of` 对 $m\le10^{-6}$ GeV 取 1：光子四动量
  算出的质量是 $10^{-9}$ 量级的数值噪声，阈值取 $10^{-12}$ 会把它当成有质量粒子。
* 取 1 在物理槽位上是精确的：$f^J_{|m|=J}(\gamma)\equiv1$ 对任意 $\gamma$；$|m|<J$ 的槽位随 $\gamma$ 发散，
  正是无质量粒子不存在的态（`test_massless_cascade.py`）。
* `node_amplitude` 对无质量子粒子只保留 $\lambda=\pm J$（`massless_lambda_slots`）。不剔除时
  $\lambda_\gamma=0$ 槽是数值最大的一槽（不乘协变项时 max 57 vs 35），不会自己消失。

### 10. 未做的事

* 拟合侧还没有协变辐射 cache 的缩并路径（`basis.py` 对它显式报错，见 §8）。
* $X(m_{\pi\pi})$ 没有闭式；允许 $T$ 随 $\gamma_f$、$q$ 做二次多项式变化后残差降到 4e-4，不是精确的。
* `photon_frame` 假定 $\psi$ 静止（实验室轴即 $\psi$ 系的轴）。$\psi$ 有 boost 的样本要先变到 $\psi$ 静止系。
* 只验证了 $f_0$、$f_2$。$J^{PC}$ 分类顶点（`radiative_vertices.py`，例 8–11 用）另有支数、秩、规范不变性的
  判据（`test_radiative_vertices.py`），未与级联对拍。

### 11. 复现生成

```bash
cd AlphaPWA
python -m agent.tensor check analyses/tensor_examples/specs/ex7_radiative_f0.toml
python -m agent.tensor check analyses/tensor_examples/specs/ex7_radiative_f2.toml
python -m agent.tensor emit  analyses/tensor_examples/specs/ex7_radiative_f2.toml
```
