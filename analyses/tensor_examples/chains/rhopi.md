# 链 `rhopi` —— psi2s → rhoprime + Pip ; rhoprime → phi + Pim ; phi → Kp + Km

> **本文件是生成物**，不要直接编辑。
> 事实部分由 [`gen_chain_docs.py`](gen_chain_docs.py) 从 [`analyses/tensor_examples/specs/ex3_rhopi.toml`](../specs/ex3_rhopi.toml) 自动导出；
> 叙述部分来自 [`notes/rhopi.notes.md`](notes/rhopi.notes.md)。
> 改完重跑：`python analyses/tensor_examples/chains/gen_chain_docs.py`

---

## 1. 拓扑（自动导出）

```text
psi2s  J=1  P=-1
├── rhoprime   J=1  P=-1  → phi + Pim
│  ├── phi        J=1  P=-1  → Kp + Km
│  │  ├── Kp         J=0  P=-1   （末态）
│  │  ├── Km         J=0  P=-1   （末态）
│  ├── Pim        J=0  P=-1   （末态）
├── Pip        J=0  P=-1   （末态）
```

**深度 = 3**（最长路径上的边数）。

## 2. 粒子表（自动导出）

| 粒子 | $J$ | 宇称 | 质量 | 角色 | 允许的 $l$ |
|---|---|---|---|---|---|
| `psi2s` | 1 | -1 | 3.686 | 顶层 | 1 |
| `rhoprime` | 1 | -1 | 1.46 | 节点 | 1 |
| `phi` | 1 | -1 | 1.019 | 节点 | 1 |
| `Kp` | 0 | -1 | 0.493677 | 末态 | - |
| `Km` | 0 | -1 | 0.493677 | 末态 | - |
| `Pim` | 0 | -1 | 0.13957 | 末态 | - |
| `Pip` | 0 | -1 | 0.13957 | 末态 | - |

## 3. 道表与逐节点 $(l,s)$（自动导出）

道表来源：**显式 `[[channel]]`**（2 条）。

| 道 | 顶层 $(l,s)$ | `rhoprime` | `phi` |
|---|---|---|---|
| `u_rho_1` | (1,1) | (1,1) | (1,0) |
| `u_rho_2` | (1,1) | (1,1) | (1,0) |

## 4. 计数律（自动导出）

| 节点 | 允许的 $(l,s)$ | $N$ |
|---|---|---|
| `psi2s` | (1,1) | 1 |
| `rhoprime` | (1,1) | 1 |
| `phi` | (1,0) | 1 |
| **合计** | | **1** |

⚠️ 深度 = 3 > 2 ⇒ omega **不可用**（它只算 `D0*D1*D2`，会静默丢掉最内层的角分布）；即使非顶层节点都只有一个 $(l,s)$ 也一样。

## 5. 表象与 `emit` 可行性（自动导出）

| 表象 | kernel | 需要手写道 | 实测 `emit` | 说明 |
|---|---|---|---|---|
| `cartesian` | `covariant` | 是 | ✅ | 1 个脚本 |
| `helicity` | `helicity` | 是 | ✅ | 1 个脚本 |
| `helicity_cascade` | `helicity_cascade` | 否 | ✅ | 1 个脚本 |

（`emit` 一列是**实测**结果 —— 逐表象单独调 `emitter.emit`，不是靠文件存在推断。）

手写道（`agent/tensor/chains/rhopi/`，4 条）：`u_rho_1`, `u_rho_1_paper`, `u_rho_2`, `u_rho_2_paper`

深度 = 3 ⇒ omega **不可用**（`spec.py` 的分级检查会直接报错，不是静默出错）。

---

## 6. 叙述：做了什么、还有什么问题（手工）

### 与 b₁ 的关系（同拓扑，关键区别是分波）

* $b_1$ 是 $1^{+-}$ ⇒ $b_1\to\phi\pi$ 允许 **S 波与 D 波**（2 个 $(l,s)$）；
* $\rho'$ 是 $1^{--}$ ⇒ $\rho'\to\phi\pi$ **只有 P 波**（1 个 $(l,s)$）。

所以 ρ′ 的**独立振幅数 = 1**（乘旁观者交换 = 2 条道）。
按计数律，omega 的信息容量**够用**（但深度 3 仍然禁用 omega，见 §4）。

⚠️ **`_1`/`_2` 的下标含义与 `b1pi` 相反**（照抄参考实现的命名）：
这里 `_1` 的旁观者是粒子 **3**，而 `b1pi` 族 `_1` 的旁观者是粒子 **4**。

两条道的区别是"哪一个 π 是旁观者"，**不是两个独立分波** —— 所以
顶层 $(l,s)$ **不是完备标签**，spec 里设 `check_channels = false`。

### 核心结论（2026-10-31 修正）：内层 ε 缩并 $p_{\rho'}$ 后，Eq.(46) 就是级联

#### 修正形式

$$
U^\mu = \epsilon^{\mu}{}_{\alpha\beta\gamma}\,p_\psi^\alpha\,\tilde T^{(1)\beta}_{(\rho'3)}\;
        \epsilon^{\gamma\delta\sigma\lambda}\,\boxed{p_{\rho'\delta}}\,
        \tilde t^{(1)}_{(\phi4)\sigma}\,\tilde t^{(1)}_{(12)\lambda}
        \;+\;(3\leftrightarrow4)
$$

论文 Eq.(46) 与参考实现 `Tensor/FUNC.py::_u_rho_{1,2}` 在方框处写的是 $p_\psi$。
外层 $\epsilon$（$\psi\to\rho'\pi$ 节点）本来就缩并 $p_\psi$，不动。

| 文件 | 内容 |
|---|---|
| [`u_rho_1.py`](../../../agent/tensor/chains/rhopi/u_rho_1.py) / [`u_rho_2.py`](../../../agent/tensor/chains/rhopi/u_rho_2.py) | **修正版**（生产用）。代码上只改 `_einsum` 的第 5 个操作数：`psi_cov` → `rho_cov`（`u_rho_1.py` 第 54、64–66 行） |
| [`u_rho_1_paper.py`](../../../agent/tensor/chains/rhopi/u_rho_1_paper.py) / [`u_rho_2_paper.py`](../../../agent/tensor/chains/rhopi/u_rho_2_paper.py) | **历史形式**：参考实现的逐式移植，与修正前的 `u_rho_*.py` 逐位相同 |
| [`CORRECTION.md`](../../../agent/tensor/chains/rhopi/CORRECTION.md) | 对照说明 |

做法照 `kstpi` 的先例（`u_PP_*` 修正版 + `*_paper.py` 历史形式 + `CORRECTION.md`）。

#### 为什么这样就是级联

$\epsilon^{\gamma\delta\sigma\lambda}p_{\rho'\delta}$ 在 $\rho'$ 静止系里等于
$m_{\rho'}\,\epsilon^{\gamma0\sigma\lambda}$。这一步同时给出两样东西：

1. $\rho'$ 静止系里 $1\otimes1\to1$ 的叉积，即逐节点级联在 $\rho'\to\phi\pi$ 节点的耦合；
2. 一个因子 $m_{\rho'}$，即 Chung, PRD 57, 431 (1998) Eq.(64) 的 $W^n$
   （$n=1$ 当 $s+\sigma+\ell-J$ 为奇数；本节点 $1+0+1-1=1$）。

所以修正版**只**与带 $W^n$ 的级联成比例。级联内核为此加了开关
`helicity_cascade.cascade_from_momenta(..., wn=True)`（默认 `False`，既有产物逐位不变）。

一般规则：手写协变式在每个节点都用**该节点母粒子**的动量去缩并 $\epsilon$，就自动带上 $W^n$。
需要 $\epsilon$ 的节点正好是 $n=1$ 的节点，不必另乘，乘了反而重复。
`ex5_kst5` 的 $K^*_5\to\phi\pi$ 节点是同一种情况（见 [`ex5_kst5`](ex5_kst5.md)）。

#### 数值

判据同 A1：协变道经 `EPS_A` 转到螺旋度基后，与级联差一个复常数。
`rel` 是最小二乘复常数下的 $\max|w-sA|/\max|w|$；
`c 散布` 是逐事例 $c(e)$ 的 $\max|c/c_0-1|$；
$k=d\log|c(e)|/d\log m_{\rho'}$（$c$ 为常数时 $k=0$）。

合成样本 `data/ex3_phipipi.npz` 前 2000 事例对比结果：

| 道 | 级联 `wn=False` | 级联 `wn=True` |
|---|---|---|
| 修正版 `u_rho_1` | rel 0.28，c 散布 1.1，**k = −1.000** | **rel 9.0e-14**，c 散布 5.1e-13，$c_0=-1/16$ |
| 修正版 `u_rho_2` | rel 0.27，c 散布 1.2，**k = −1.000** | **rel 7.4e-14**，c 散布 3.1e-13，$c_0=-1/16$ |
| 历史形式 `u_rho_1_paper` | rel 0.36，c 散布 21，k = +0.48 | rel 0.59，c 散布 24，k = +1.48 |
| 历史形式 `u_rho_2_paper` | rel 0.34，c 散布 7.5，k = +0.50 | rel 0.56，c 散布 8.0，k = +1.50 |

真实数据前 2000 事例：修正版与 `wn=True` 的级联
c 散布 5.7e-14 / 6.0e-14，全局残差 3.9e-15。

读法：

* 修正版配 `wn=False` 时 $k=-1.000$，即 $c\propto 1/m_{\rho'}$，正好差一个 $W^n$；
  配 `wn=True` 后到机器精度，两道共用同一个常数 $-1/16$。
* 历史形式两种都对不上，且 $k$ 不是整数：$p_\psi$ 带进来的是与 $\rho'$ 运动有关的因子，
  不是单纯少了一个质量。

### 以前的结论为什么错了（"边界 3"作废）

修正前本文件的结论是："Eq.(46) 中间没有投影算符，与'逐节点核 + 常数复系数'的级联是两种不同的振幅"
（README 的"已知边界 3"）。现在知道这是两处问题叠在一起：

1. **公式**：内层 $\epsilon$ 缩并 $p_\psi$，不在 $\rho'$ 系里耦合；
2. **级联内核**：当时没有 $W^n$。

只改其中一处都对不上，所以当时逐项排除时每一项都"无效"：

| 当时试过的 | 当时的结论 | 现在的解释 |
|---|---|---|
| 内层 $\epsilon$ 换成 $p_{\rho'}$ | 没改善（rel 0.294 → 0.362） | 对照的级联没有 $W^n$，换完后差 $1/m_{\rho'}$（$k=-1$），常数复系数吸收不了 |
| 内层 $(l,s)$ 加项 | 不存在别的项（宇称 + 三角只允许 $(1,1)$） | 仍然成立；失配本来就不在分波上 |
| 事件依赖标量因子（$q_{\text{内}}$、$B_1$、$q_{\text{外}}$、$m^2_{\rho'}$、$\gamma_\phi$、$\gamma_\pi$） | 残差不降反升（0.32 … 0.55） | 乘在历史形式上：它差的不是单个标量因子（上表 $k$ 非整数）。列表里也没有 $m_{\rho'}$ 的一次方 |
| 两棵树 × 两种参考系 × 四组内层 $(l,s)$ 穷举 | 最好 2.100e-01 | 同上，都是在历史形式上试的 |
| 插入 $\tilde g(p_{\rho'})$ 投影 | 最好 6.4e-02 | 不需要投影算符：$\epsilon\cdot p_{\rho'}$ 本身就是 $\rho'$ 系里的耦合 |

当时的三条独立证据（直接最小二乘 2.72e-01、逐事例 $c(e)$ 散布 3.4e+01、子空间主角 16 度）
**对历史形式仍然成立**，它们证明的是"历史形式不是级联"，不是"ρ′ 不能写成级联"。

"级联内核在真正的级联上是精确的（b₁ 8 条道到 1e-14）"这一点仍然对：b₁ 的节点都是 $n=0$，
`wn` 开不开都一样。但"不是内核能力不足"这句话**说错了一半**：$n=1$ 的节点内核确实少了 $W^n$，
只不过它是约定问题（Chung Eq.64 带、旧内核不带），不是 bug，现在用开关表达。

### 审阅意见指出的一处错误（已改正）

报告初稿在论证"不需要翻 lambda 轴"时，声称 φf₂ 覆盖了 $J=2$/$J=4$ 的行序。
**这是错的**：`phif222`/`phif243` 里的 2、4 是**顶层 $L$**，母粒子 ψ 的 $J$
仍是 1，末轴还是 3 行。

正确的 $J>1$ 检验用 `X(J) → 0+0` 链（此时 $\lambda_b=\lambda_c=0$、$\delta=0$，
级联退化成纯 Wigner-D），配独立闭式 $d^J_{m,0}$：$J=1..4$ 全部逐行对上。

这个错误不影响 ρ′ 的结论。

### 秩亏的澄清（审阅意见）

$A_{\text{top}}$ 秩 2（$\lambda_{\text{res}}=0$ 槽无 CG 权重），
所以"残差 ~0 ⇒ $v$ 唯一"这句话**严格说是错的**：$v$ 只在**像空间**唯一。
实测 $W_{\text{cov}}$ 确实落在像空间里（$\|A_{\text{top}}v-W\|/\|W\|$
中位数 3.4e-16），而 $R$ 检验只在两个非零槽（$\lambda_{\text{res}}=\pm1$）上做 ——
正好是唯一确定的那两维。所以 $R$ 的结论不受秩亏影响。

### 还有什么问题

| 项 | 状态 |
|---|---|
| 构造性重写 Eq.(46) | ✅ **已做**：内层 $\epsilon$ 缩并 $p_{\rho'}$，与 `wn=True` 的级联到 1e-13（合成）/ 4e-15（真实）。论证是 $\rho'$ 静止系里的一步代数加数值验证，没有写成一般的代数证明 |
| spec 的 `helicity_cascade` 表象 | ✅ `ex3_rhopi.toml` 已设 `wn = true`，`rhopi_casc.npy` 与协变/螺度 cache 只差整体常数 |
| A1 判据 | ✅ 修正版与 `wn=True` 级联对拍 rel ≤ 5.3e-15 |
| `rho` 的质量 | ⚠️ spec 里写 `mass = 1.46`，只是占位；协变道函数对任意四动量都成立 |

### 复现

```bash
cd AlphaPWA
python -m agent.tensor check analyses/tensor_examples/specs/ex3_rhopi.toml
python -m agent.tensor emit  analyses/tensor_examples/specs/ex3_rhopi.toml
```

### 相关

* [`CORRECTION.md`](../../../agent/tensor/chains/rhopi/CORRECTION.md) —— 修正说明
* [链 `b1pi`](b1pi.md) —— 同拓扑的对照（Eq.47–50 本来就是级联，节点都是 $n=0$）
* [链 `ex5_kst5`](ex5_kst5.md) —— 另一个 $n=1$ 节点，A1 同样要 `wn=True`
* [链索引](README.md)
