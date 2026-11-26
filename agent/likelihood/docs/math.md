# 当前 likelihood 的数学结构

> 本文写的是 `agent/likelihood/reference.py` **现在**在算的东西 —— 不是它将来可能算什么。
> 每一条等式都在 `agent/likelihood/verify/verify_math.py` 里被独立重算过（不拿 `jax.grad` 验
> `jax.grad`），跑一次就知道文档和代码有没有漂移：
>
> ```bash
> cd AlphaPWA
> python -m agent.likelihood.verify.verify_math
> # => 全部通过   （5 个 case/表象组合共 44 项 + 跨表象 7 项 = 51 项）
>
> # 传播子与 dplex 公式独立核对
> python -m agent.likelihood.verify.verify_propagators
> python -m agent.likelihood.verify.verify_fractions
> # => 全部通过
> ```
>
> **范围**：张量缓存 → 振幅（含逐道传播子）→ 强度 → 似然（形状 + 归一化 +
> 可选份额罚项）→ 梯度。**还没有**高斯先验，也没有独立的 truth 样本
> （§5.2、§9、§10 记了这两件事的影响）。

---

## 记号

| 符号 | 含义 | 代码 |
|---|---|---|
| $R$ | 共振族（一份 spec） | `Case.families` |
| $\mathcal{C}_R$ | 族 $R$ 的道表，$n_R = \lvert\mathcal{C}_R\rvert$ | `[[channel]]` |
| $e$ | 事例 | 张量的第 1 轴 |
| $i$ | 道 | 张量的第 0 轴 |
| $k$ | 末轴槽位 | 第 2 轴 |
| $N_d, N_{mc}$ | data / MC 事例数 | `--n-data` / `--n-mc` |
| $g_i$ | 道 $i$ 的复耦合 | `const + i·theta` |
| $T_i(e,\mu)$ | 协变张量缓存，$\mu=x,y,z$ | `cartesian` |
| $W_i(e,\lambda)$ | 级联螺旋度缓存，$\lambda=+1,0,-1$ | `helicity_cascade` |

两个约定是**承重**的，写错了不会报错、只会算出错数：

* 协变侧末轴是**洛伦兹指标** $\mu$，横向分量固定取 $(x,y)$ —— 与 $k$ 无关；
* 级联侧末轴是**螺旋度槽位** $\lambda$，横向取 $(+1,-1)$。

---

## 1. 参数化

每道一个复耦合，拆成两个**实**参数：

$$g_i \;=\; c_i + \mathrm{i}\,t_i,\qquad c_i, t_i\in\mathbb{R}$$

拟合向量 $x=(c_1,t_1,c_2,t_2,\dots)$，长度 $2\sum_R n_R$。

**为什么不用复参数直接拟合**：$x\in\mathbb{R}^{2n}$ 时 $`\texttt{jax.grad}`$ 与
$`\texttt{jvp}`$ 都在实空间里，没有复梯度的共轭约定问题。这一点在写 HVP 时
省掉整整一类 bug（README §6 记的那个 `grad_vs_fd_rel ≈ 1.5` 就是共轭约定造成的）。

固定项（`fixed = true`）不参与拟合，但从文件取值参与计算：

$$x_{\text{full}} \;=\; \mathrm{scatter}(x_{\text{free}};\ \text{fixed 项用文件里的值})$$

---

## 2. 振幅

每个道可以有自己的传播子，所以**先逐道乘线形，再对道求和**，最后族间相干相加：

$$V_i(e,k)\;=\;\Bigl[\prod_{j\in\mathcal{P}(i)} f_j\bigl(s_j(e)\bigr)\Bigr]\, W_i(e,k)
\qquad\text{（有效张量）}$$

$$A_R(e,k)\;=\;\sum_{i\in\mathcal{C}_R} g_i\, V_i(e,k),\qquad
A(e,k)\;=\;\sum_{R} A_R(e,k)$$

* $k$ 对所有族是**同一个**末轴（协变侧都是 $\mu$，级联侧都是 $\lambda$）——
  这是"同一批末态、不同共振族能相干"的前提；
* $\mathcal{P}(i)$ 是道 $i$ 的传播子集合，可以空（$\prod=1$）、可以多个
  （如 $b_1\to\phi\pi$ 有 $b_1$ 与 $\phi$ 两个线形）；
* $s_j(e)=\bigl(\sum_{\ell\in\text{leaves}(j)} p_\ell\bigr)^2$ 逐事例取值，
  叶子由 spec 的树（含逐道 `tree` 覆盖）展开。

> **⚠️ 顺序是承重的。** 先对道求和再乘线形 = 假设整族共用一个 $f$，那是
> 旧实现（且当时 $f\equiv1$ 所以看不出来）。一旦 $f_i$ 逐道不同，
> 两种顺序给出**不同**的 $A$ —— 而它们的强度差异不是一个小量。

$$f_j \in \{\text{none},\ \mathrm{BW},\ \mathrm{BW}_{\text{rel}},\ \text{flatté}_{980},\ \text{flatté}_{1270},\ \text{flatté}_{500}\}$$

公式见 §10 与 `agent/likelihood/verify/verify_propagators.py` 的逐值对比。

协变侧存的是实张量，但 $g_i$ 是复数，所以 $A_\mu\in\mathbb{C}$。

---

## 3. 横向投影（$e^+e^-$ 初态的强度）

$$I(e)\;=\;\sum_{k\in\mathcal{K}}\bigl\lvert A(e,k)\bigr\rvert^2,
\qquad
\mathcal{K}=\begin{cases}
\{x,y\} & \text{协变}\\ \{+1,-1\} & \text{级联}
\end{cases}$$

**取 $\lvert A\rvert^2$ 而不是 $\mathrm{Re}^2$**：$g_i$ 复，$\mathrm{Re}$ 会丢掉
虚部。在纯实耦合时两者恰好相等 —— 于是这个 bug 会被掩盖，直到你用上复相位。

---

## 4. 跨表象的等价性

$\mathrm{EPS\_A}$ 把协变张量线性地变成螺旋度振幅：

$$W_i(e,\lambda) \;=\; \sum_{\mu} (\mathrm{EPS\_A})_{\lambda\mu}\, T_i(e,\mu),
\qquad
\mathrm{EPS\_A}=
\begin{pmatrix}
\tfrac{1}{\sqrt2} & -\tfrac{\mathrm{i}}{\sqrt2} & 0\\
0 & 0 & 1\\
-\tfrac{1}{\sqrt2} & -\tfrac{\mathrm{i}}{\sqrt2} & 0
\end{pmatrix}$$

行序 $\lambda=+1,0,-1$。因为变换是**逐个 $e$ 线性**的，对 $i$ 的求和可以交换：

$$I_{\text{casc}}(e)
= \sum_{\lambda=\pm1}\Bigl\lvert\sum_i g_i W_i(e,\lambda)\Bigr\rvert^2
= \sum_{\mu=x,y}\Bigl\lvert\sum_i g_i T_i(e,\mu)\Bigr\rvert^2
= I_{\text{cart}}(e)$$

这是**逐事例的恒等式**，不是统计意义上的近似。实测：

| 场景 | 残差 |
|---|---|
| `psi` 静止 + 中间态在壳（合成数据） | ~1e-15 |
| tf-pwa 四体相空间（中间态离壳） | ~1e-7 |
| `ex3_rhopi`、`ex6_rr`、`ex6_f2s` | 0.3 – 1.0（**形状不同**，恒等式不成立） |

前两档是"同一振幅、只差逐道常数 $c_i$"（§5）；第三档是两个**不同**振幅，
数学上就不该相等（README「已知边界」）。

### 4.1 逐道标定常数

同一个 spec 的两份 cache 不是同一个数组，而是

$$W_i(e,\lambda) \;=\; c_i \cdot C_i(e,\lambda)$$

$c_i$ 是**每族一个实系数**（逐道只有符号 ±1），**不是**逐道复常数。实测：
`|Im c|/|Re c| ~ 1e-18`（纯噪声）；`psi_pipipi0`/`psi_kkpi0` 的相位精确是
−90°（同一个全局相位），归一化掉之后同族内 `|c|` 逐道完全相同
（`525.044, 525.044, 525.044`）。

从数据反解（最小二乘）：

$$c_i \;=\; \frac{\langle C_i \mid \mathrm{EPS\_A}\,T_i\rangle}{\langle C_i \mid C_i\rangle}$$

`case.py build <case> --only calibrate` 把它写进 `tensors/index.toml`，
`likelihood.py` 在读盘时**乘进级联侧**。

**顺序很重要：先乘 $c$，再归一化。** 归一化之后

$$\frac{T_i c_i}{\overline{|T_i c_i|}} = \frac{T_i}{\overline{|T_i|}}\,\mathrm{sign}(c_i)$$

$|c_i|$ 被完全吸收，只剩 $\mathrm{sign}(c_i)=\pm1$。这就是"归一化把标定吸收
干净"的准确含义。顺序反了（先归一化再乘 $c$），$|c|$ 就没被吸收，同族在两
表象下会差 $|c|$ 倍 —— 实测 6~51 倍。

> ⚠️ 方向：$c$ 的定义是 $W = c\cdot C$。要让两侧可比，必须让级联侧乘 $c$。
> 乘反方向会差 $c^2$，强度上差 $c^4$ —— 实测能到 $10^6$ 倍，很显眼但极易被
> 当成"物理不同"。

**这一步对物理结果没有影响。** 每条道都有自己自由的复耦合 $g_i$，所以

$$W_i \to c_i W_i \quad\Longleftrightarrow\quad g_i \to g_i/c_i$$

振幅一个字都不变（实测 $I$ 相对差 $2.1\times10^{-16}$）。乘与不乘的唯一区别
是**拟合出来的 $g_i$ 的数值含义**（"以哪一份 cache 为单位"）。

所以：

* 标定**不是**"让两个表象一致"的必要条件 —— 一致性是自动的（由 $g_i$ 的自由
  度保证），标定只是选一个方便的**单位**；
* 手写/生成的 likelihood **不需要**这一段。要跨表象对比 $g_i$ 时，事后换算
  $g_i^{\text{cart}} = g_i^{\text{casc}} \cdot c_i$ 即可；
* 唯一真正跨表象不一致的是形状残差 $>10^{-6}$ 的族（`ex3_rhopi` 0.31、
  `ex6_rr` 0.98、`ex6_f2s` 1.00）—— 那是缺投影算符/自旋投影错配，
  **乘常数救不了**，只能如实排除。实测 `ex3_rhopi` 两基 $I$ 差 1.00，
  而其余三族差 $\sim10^{-7}$。

### 逐道归一化

在把张量交给振幅之前，先做一次逐道缩放：

$$T_i(e,k) \;\longrightarrow\; T_i(e,k)\,/\,\bar T_i,\qquad
\bar T_i = \frac{1}{N}\sum_e \sqrt{\textstyle\sum_k |T_i(e,k)|^2}$$

对**全份张量**取平均（不随 `--n-data/--n-mc` 变，同一份 cache 永远给同一个因子）。

**为什么需要**：未归一化时各道 $\bar T_i$ 差到 **890 倍**（`psi_kkpipi` 实测：
`u_FF_1` 2252 vs `u_SS_1` 2.83）。同一个 $|g|=0.1$ 在各道上产生的贡献因此
差 800 倍，参数空间严重病态。

**为什么它不改变物理**：$\bar T_i$ 是**逐道**的标量，而每条道都有自己自由的
复耦合 $g_i$，所以

$$T_i \to T_i/\bar T_i \quad\Longleftrightarrow\quad g_i \to g_i\,\bar T_i$$

似然面是**同一个面**，只是换了坐标。`Case` 在加载时把 $\bar T_i$ 折进
`param_scale`，于是 `initial()` 仍指向同一个物理点 —— 实测
$\mathcal L_{\text{raw}}(x_0) = \mathcal L_{\text{norm}}(x_0)$，相对差 $0$。

⚠️ 这一步**不能**和"跨表象标定" $c_i$ 混起来：$c_i$ 是两份 cache 之间的
差异（且同样可被 $g_i$ 吸收），$\bar T_i$ 是单份 cache 内部的尺度。两者
形式相同、目的不同、都不能改变物理。

**实测收益**（`psi_kkpipi`，只拟合耦合，同一起点）：

| 步数 | $\mathcal L$ raw | $\mathcal L$ norm |
|---|---|---|
| 50 | 3708.9 | 5338.6 |
| 200 | 3409.8 | 3815.3 |
| 400 | 3394.3 | 3408.9 |
| 2000 | **3394.3**（314 步停滞）| **3069.6**（988 步）|

收益**不是"起步快"**（前期确实更慢），而是"能走到更低的极小"：raw 在 314 步
就因相对下降停滞而卡住，归一化则一路降到 3069.6。这是条件数改善的典型表现。

**标定残差本身是判据**：$\lvert W_i - c_i C_i\rvert/\lvert W_i\rvert$ 的最大值

| 残差 | 结论 | 处理 |
|---|---|---|
| $\lesssim10^{-9}$ | 逐位同一振幅 | 标定 |
| $10^{-9}\sim10^{-6}$ | 同一振幅，残差来自中间态离壳 | 标定 |
| $>10^{-6}$ | **形状不同** | **不标定**，标为不可比并排除 |

第三档要是硬标定，等于用最小二乘把一个真实差异"摊平"成一个假的常数因子。
实测 `psi_phi4pi` 那样会得到 $I_{\text{rel}}\sim10^4$ 的纯噪声。

---

## 5. 似然

扩展似然（extended）：

$$\boxed{
-\ln\mathcal{L}(x)\;=\;
\underbrace{\sum_{e\in\text{data}}\bigl(-\ln I(e)\bigr)}_{\text{形状项}}
\;+\;
\underbrace{N_d\,\ln\!\Bigl(\frac{1}{N_{mc}}\sum_{e\in\text{mc}} I(e)\Bigr)}_{\text{归一化项}}
\;+\;
\underbrace{C_{\rm frac}(x)}_{\text{份额罚项（可选）}}
\;+\;
\underbrace{C_{\rm prior}(x)}_{\text{高斯先验（可选）}}
}$$

代码里前两处都有 `max(·, tiny)` 保护（$I$ 可能下溢到 0）。

第三项默认**关闭**（`fraction_penalty = 0`），与加入它之前逐位相同；
开启后是

$$C_{\rm frac}=w\bigl(f_{\rm total}-t\bigr)^2,\qquad
w=\texttt{fraction\_penalty},\quad t=\texttt{fraction\_target}\ (\text{默认 }1.1)$$

详见 §5.2。

第四项（高斯先验）同样默认**关闭**（`prior_penalty = 0`）：

$$C_{\rm prior}=w\sum_{r\in\text{free}}\frac{(x_r-x_r^0)^2}{2\sigma_r^2},
\qquad w=\texttt{prior\_penalty}$$

$x_r^0$ 取 `free_params.toml` 的 `value`（**初值**），$\sigma_r$ 取 `error`。
$\sigma_r\le 0$ 的项跳过（"没给误差" ≠ "误差为零"，后者会让该项发散）。

> ⚠️ **$\sigma$ 的量级决定先验有多强。** `case.py` 现在写的是
> $\sigma=0.05\lvert x\rvert$（传播子）与 $0.01\cdot\texttt{coupling\_scale}$
> （耦合），这是**占位值**，不是拟合出来的误差。实测 `psi_kkpipi` 全部 48 个
> 自由参数都落在 $(0.001, 0.073)$，所以整体偏移 0.01 就带来 $C_{\rm prior}=2003$
> —— 与形状项（$\approx5800$）同量级。真要用于物理分析，必须先把 $\sigma$
> 换成真实的不确定度（外部先验通常在拟合后或取 PDG 值回填）。
>
> 中心取初值或显式表（而非下标映射）是有意的：若用手写下标（`(0, 0.98, 10.0)`），
> 参数顺序一变就错位。这里用路径表配初值/中心，重建参数后自动跟着走。

* **形状项**：data 上的 $-\ln I$。$I$ 是"未归一化的强度"，绝对大小无关，
  只有逐事例的相对分布有信息；
* **归一化项**：$N_d\ln\langle I\rangle_{mc}$。$\langle I\rangle_{mc}$ 是
  MC 上的平均强度，充当积分 $\int I\,\mathrm{d}\Phi$ 的估计 —— 这就是
  "接受-拒绝"归一化的标准做法；
* 没有因子 2（不是 $-\ln$ 似然的两倍），所以 $\partial^2/\partial x^2$ 的
  曲率可以直接当 Fisher 信息用。

### 5.1 一个重要的退化：默认 data 与 MC 是同一批事例

`--n-data` / `--n-mc` 默认取 0，代码取 $N_d=N_{mc}=N$ 整份缓存，
于是 `t_data` 与 `t_mc` **逐位相同**。此时

$$-\ln\mathcal{L}\;=\;\sum_e\bigl(\ln I(e)\bigr)+N\ln\bar I
\;=\;N\Bigl[\ln \bar I-\overline{\ln I}\Bigr]
\;=\;N\ln\frac{\mathrm{AM}(I)}{\mathrm{GM}(I)}$$

即 $N$ 倍的 "算术平均 / 几何平均" 的对数。由 AM–GM 不等式，这个量 $\ge 0$，
且**只依赖 $e$ 上的分布**、与整体缩放无关。

实测（`psi_kkpipi`，$N=20000$）：$-\ln\mathcal{L}=19744.5924$，
$N\ln(\mathrm{AM}/\mathrm{GM})=19744.5924$，$-\ln\mathcal{L}/N=0.98723$。

> 这不是 bug，但它意味着**默认参数下的似然不是在"拟合数据"**，而是在最小化
> 一个自归一化的形状差异。演示链路够用；真要拟合就得传不重叠的
> `--n-data` / `--n-mc`（代码切的是两段不重叠的区间）。

### 5.2 份额（fraction）与份额罚项

对应 `fraction_values` + `fraction_penalty` 罚项（先相干求分母、再逐族求分子）。
逐族振幅由 `_family_amplitudes` 给出，**不对族求和**。

$$D\;=\;\sum_{e,k}\Bigl\lvert\sum_{R}A_R(e,k)\Bigr\rvert^2,
\qquad
F_R\;=\;\sum_{e,k}\bigl\lvert A_R(e,k)\bigr\rvert^2$$

$$f_R=\frac{F_R}{D},\qquad f_{\rm total}=\sum_R f_R$$

**分母相干、分子不相干**，两者对 $R$ 的处理不同。这不是笔误，后果也很具体：

$$f_{\rm total}-1\;=\;\frac{\sum_R F_R-D}{D}$$

右端就是交叉项（干涉）的相对大小，可正可负（相消干涉时 $D<\sum_R F_R$，
于是 $f_R$ 可以**略大于 1**）。所以 $f_{\rm total}$ 不必等于 1，常见默认目标
常设在 **1.1** 而不是 1。把它写成"先算份额再归一化"会把这个信息
整个抹掉（$f_{\rm total}\equiv1$，罚项退化成常数）。

实测（`psi_kkpipi`，$N_d=3000$）：$f_{\rm total}=0.97999$，
$\sum_R F_R-D=-0.0200\,D$；改成逐族先归一则会得到 $1.000000$。

> ⚠️ **单族 case 的罚项是常数。** 只有一个族时 $D\equiv\sum_R F_R$（没有
> 交叉项），所以 $f_{\rm total}\equiv1$ 与参数无关，$C_{\rm frac}=w(1-t)^2$
> 是个常数、梯度恒为 0（实测 `psi_omega_kk`：$|g|_{\max}=0$）。这不是 bug，
> 但意味着**份额罚项对单族 case 没有任何约束作用** —— 别去调权重。

> **⚠️ 份额依赖表象，比强度更敏感。** 实测 `psi_kkpipi`（$N_d=3000$）：
> cartesian 给 $f_{\rm total}=0.97999$、逐族 $[5.3\times10^{-3},0.205,1.2\times10^{-5},0.769]$；
> helicity_cascade 给 $0.98143$、$[7.2\times10^{-8},0.207,1.2\times10^{-5},0.775]$。
> 差异全部来自 `ex3_rhopi` —— 它的标定残差是 0.31（§4 的已知边界），
> 被排除在标定之外，于是两个表象下这一族的**绝对尺度**不同。份额是比值，
> 分母里还有别的族，所以一个族的尺度偏差会同时改动所有份额。
> 这与"强度跨表象差 1e-7"不矛盾：那条判据只在**标定有效**的族上成立。

`fraction_prefix` 选择用哪一段事例算份额。也可以配置独立的 `truth` 样本，
否则默认复用 data 或 mc 段。见 §11 与 `agent/likelihood/build/p4.py`。

---

## 6. 整体缩放与相位对称性

$I$ 是 $A$ 的二次型，$A$ 对 $g$ 线性，所以对**任意复数** $s$：

$$g\;\to\;s\,g\ \Longrightarrow\
A\to sA\ \Longrightarrow\
I\to\lvert s\rvert^2 I$$

形状项变化 $-N_d\ln\lvert s\rvert^2$，归一化项变化 $+N_d\ln\lvert s\rvert^2$，
**精确抵消**：

$$-\ln\mathcal{L}(s\,g)\;=\;-\ln\mathcal{L}(g)\qquad \forall s\in\mathbb{C}$$

实测：$s$ 从 $10^{-4}$ 到 $10^{3}$、相位任意，$\lvert\Delta\mathcal{L}\rvert\le10^{-10}$。

这带来两个**精确的零方向**（不是数值病态，是解析的）：

| 方向 | 实参表示 | 含义 |
|---|---|---|
| $\partial\mathcal{L}/\partial\ln\lvert g\rvert=0$ | $g\cdot x$（$x$ 为实参向量） | 整体模长 |
| $\partial\mathcal{L}/\partial\arg g=0$ | $J\,g$，$J$ 为逐道 $90^\circ$ 旋转 | 整体相位 |

因此 $g^\top H g=0$、$(Jg)^\top H(Jg)=0$，Hessian 有**至少 2 个零本征值**，
$-\ln\mathcal{L}$ 在这些方向上是常数。数值验证（`verify_math.py`）：

| 量 | 典型值 |
|---|---|
| $\nabla\mathcal{L}\cdot x$ | $\le10^{-11}$ |
| $\nabla\mathcal{L}\cdot Jx$ | $\le10^{-11}$ |
| $x^\top H x$ | $\le10^{-11}$（而 $\lvert H\rvert_{\max}\sim10^{5}$）|

**对拟合的后果**：这是一个**规范冗余**，不是一个平坦的物理方向。

* 用 L-BFGS-B 之类只用梯度的优化器：梯度在这些方向上为 0，不会被它带偏，
  但收敛后 $g$ 的整体模长/相位是没有意义的 —— 只有**比值** $g_i/g_j$
  （等价地：道的相对份额与相对相位）有物理意义；
* 用 Newton-CG / HVP 求解时，Hessian 奇异，必须加阻尼 $\lambda I$ 或显式
  固定一个道（把它的 $c,t$ 冻结）；
* 报"参数误差"时要用伪逆，或者先投影掉这两个方向，否则协方差矩阵发散。

> ⚠️ 需要注意的还有 $\lvert s\rvert$ 之外的**部分**对称性：如果某个族只有
> 一个道，或某两个族的道表完全成比例，就会出现**更多的**零方向。上面的
> 2 个是任何 case 都有的下界。

---

## 7. 梯度闭式（`jax.grad` 就是在算这个）

记横向槽位集合 $\mathcal{K}$，$A^d_e=A(e,k)$ 在 data 上，$A^{mc}_e$ 在 MC 上。

**第一步**：$\partial I(e)/\partial g_i^*$。由 $I=\sum_k A_kA_k^*$、
$A_k=\sum_i g_iW_{i,k}$，有 $\partial A_k/\partial g_i^*=0$、
$\partial A_k^*/\partial g_i^*=W_{i,k}^*$：

$$\frac{\partial I(e)}{\partial g_i^*}\;=\;\sum_{k\in\mathcal{K}} A_k\,W_{i,k}^*
\;\equiv\; u_{e,i}$$

**第二步**：链式。注意 $-\ln\mathcal{L}$ 对 $g^*$ 的偏导（Wirtinger，
$\partial/\partial g^*$ 保持 $g$ 不变）：

$$v_i \;=\; \frac{\partial(-\ln\mathcal{L})}{\partial g_i^*}
\;=\;\sum_{e\in d}\frac{-1}{I_e}\,u^{d}_{e,i}
\;+\;\frac{N_d}{\langle I\rangle_{mc}}\cdot\frac{1}{N_{mc}}
\sum_{e\in mc}u^{mc}_{e,i}$$

**第三步**：回到实参数。$g_i=c_i+\mathrm{i}t_i$，$\partial g_i/\partial c_i=1$、
$\partial g_i/\partial t_i=\mathrm{i}$，于是

$$\boxed{
\frac{\partial(-\ln\mathcal{L})}{\partial c_i}=2\,\mathrm{Re}\,v_i,
\qquad
\frac{\partial(-\ln\mathcal{L})}{\partial t_i}=-2\,\mathrm{Im}\,v_i
}$$

因子 2 来自 $g$ 与 $g^*$ 两侧各贡献一次；负号来自 $\mathrm{i}$ 的共轭。
**这两处是手推时最容易错的地方**，而且它们的"暴露条件"不一样：

### 7.1 传播子参数的梯度（与耦合**不同**）

传播子进的是乘积 $V_i=f_iW_i$ 而不是线性系数，所以它不能照抄上式。记
$u_{e,i}=\sum_k A_kV_{ik}^*$（上式里的那个量），则

$$\frac{\partial A_k}{\partial\theta_j}
=\sum_i g_i\frac{\partial \log f_i}{\partial\theta_j}V_{ik},
\qquad
\frac{\partial I_e}{\partial\theta_j}
=2\,\mathrm{Re}\sum_i\frac{\partial\log f_i}{\partial\theta_j}\,g_i\,u_{e,i}$$

注意 $A_k^*V_{ik}$ 与 $u_{e,i}=A_kV_{ik}^*$ **差一个共轭**，所以正确形式是
$g_i u_{e,i}$，不是 $g_i u^*_{e,i}$：

$$\boxed{
\frac{\partial(-\ln\mathcal L)}{\partial\theta_j}
=2\,\mathrm{Re}\sum_{e}\Bigl(\frac{\partial\log f_i}{\partial\theta_j}\Bigr)
\,g_i\,u_{e,i}\,w_e
},\qquad
w_e=\begin{cases}-1/I_e & e\in d\\[2pt]
\dfrac{N_d}{N_{mc}\langle I\rangle_{mc}} & e\in mc\end{cases}$$

> **为什么这处特别容易错**：单族的**纯实耦合**情形下 $u=\mathrm{conj}(u)$，
> 所以三种写法（$g u$、$g u^*$、$v$）都会"跑通"。实测 `psi_pipipi0` 的
> $m_\rho$ 梯度：$-2.9\times10^{-3}$ / $+5.3\times10^{-3}$ / $+2.0\times10^{-2}$，
> 只有第一个等于 `jax.grad` 的 $+1.549\times10^{-3}$。

实测闭式与 `jax.grad`（含传播子参数）：

| case / 表象 | $n_{\text{free}}$ | rel |
|---|---|---|
| `psi_pipipi0` / cartesian | 24 | 2.0e-10 |
| `psi_kkpipi` / cartesian | 48 | 5.8e-10 |
| `psi_phi4pi` / cartesian | 82 | 2.0e-09 |
| `psi_omega_kk` / cartesian | 16 | 6.6e-10 |

（这几行的残差全部来自$\partial\log f/\partial\theta$ 那一处**中心差分**。
复步长在这里帮不上忙：$f$ 本身是复值函数，`(f(θ+ih)-f(θ))/(ih)` 要减两个
相近的复数，$h<10^{-8}$ 就开始丢有效位 —— 实测 $h=10^{-15}$ 时误差升到
$10^{-2}$，$h=10^{-25}$ 直接归零。要彻底消掉，得按每种 propagator 手写
解析导数；对现在的用途（验证 jax 梯度）没有必要。）

---

| 错误 | `psi_omega_kk`（单族） | `psi_kkpipi`（4 族） |
|---|---|---|
| 符号写成 $+2\mathrm{Im}$ | rel $=1.59$ ✗ | rel $=0.62$ ✗ |
| $A$ 用**本族**而不是**总**振幅 | rel $=9.9\times10^{-15}$ ✓（假通过） | rel $=0.56$ ✗ |

第二行是真正危险的：单族时"本族振幅 $\equiv$ 总振幅"，错误被**结构性地**
掩盖，只有多族 case 能发现。所以 **`psi_omega_kk` 不能用来验梯度**，
必须至少用一个多族 case。`verify_math.py` 因此固定跑 `psi_kkpipi`
（4 族）与 `psi_phi4pi`（3 族）。

实测闭式 vs `jax.grad`：

| case / 表象 | $\max\lvert g_{\text{cl}} - g_{\text{jax}}\rvert/\max\lvert g_{\text{jax}}\rvert$ |
|---|---|
| `psi_kkpipi` / cartesian | 3.1e-14 |
| `psi_kkpipi` / helicity_cascade | 3.3e-14 |
| `psi_phi4pi` / helicity_cascade | 7.7e-15 |
| `psi_omega_kk` / cartesian | 9.8e-15 |
| `psi_pipipi0` / cartesian | 3.1e-15 |

---

## 8. 为什么梯度自检要和中心差分比

`jax.grad` 的闭式对上了，只说明**导数算对了**；还得确认 `jax.grad` 的实现
没问题。所以 `--check` 做两层：

1. **grad vs FD**：$\bigl(g(x+\epsilon v)-g(x-\epsilon v)\bigr)/2\epsilon$，$\epsilon=10^{-6}$；
2. **HVP vs FD**：$\mathrm{jvp}(\nabla\mathcal{L},v)$ 对 $\nabla\mathcal{L}$ 再做差分。

参数是实数，所以第 1 步直接对 $x$ 扰动即可，不需要分别扰 Re/Im ——
那是"复参数直接拟合"才需要的额外处理（见注 2）。

实测全部 case：grad $\le4.6\times10^{-9}$，HVP $\le6.1\times10^{-6}$。

> **注 1**：HVP 的误差比 grad 大三个数量级，原因不在实现，而在**差分本身
> 的条件数**。HVP 是二阶量，中心差分的截断误差与舍入误差（$\propto\eta/\epsilon$）
> 都被再放大一次；$6.1\times10^{-6}$ 已经是 $\epsilon=10^{-6}$ 下的合理值。
>
> **注 2**：有一条早期教训（复参数 FD 必须分别扰 Re/Im，且
> `jax.grad` 返回 $\mathrm{d}f/\mathrm{d}\mathrm{Re}-\mathrm{i}\,\mathrm{d}f/\mathrm{d}\mathrm{Im}$）
> 是**早期原型**（已归档，不在本包里）用复参数直接拟合时踩的。
> 现在 $g_i=c_i+\mathrm{i}t_i$ 从一开始就是实参数，这一类问题在结构上不存在；
> 代价是参数数目翻倍（$n_{\text{free}}=2\sum_R n_R$）。

---

## 9. 似然骨架与扩展能力

| 项 | 标准参考骨架 | 本文 / 生成似然 |
|---|---|---|
| 形状项 $-\sum\ln I$ | ✓ | ✓ |
| 归一化项 $N_d\ln\langle I\rangle_{mc}$ | ✓ | ✓ |
| 份额罚项 $w(f_{\rm total}-t)^2$ | ✓（可关） | ✓（可关，§5.2） |
| 高斯先验 $\sum(x-x_0)^2/2\sigma^2$ | ✓（可关） | ✓（按 `case.toml` 开关） |
| 传播子 $f_i(s)$（BW / flatté） | ✓ 每族一个 | ✓ **逐道可不同、可多个** |
| 逐族振幅 | 固定道组 | 任意族（读 spec） |

传播子的公式对应 `agent/likelihood/formulas/propagators.py`（`BW`、`BW_relativity`、
`flatte980`、`flatte1270`、`flatte500` 及 `tf-pwa` 变体），由
`agent/likelihood/verify/verify_propagators.py` 在 9 个 $s$ 上与参考表达式逐值对比（rel ≤ 2e-16）。

两处扩展能力：

* 一个族可以配置多个传播子相乘（`[[family.aux_propagator]]`，如 $b_1\to\phi\pi$ 的 $b_1$ 与 $\phi$ 两个 BW 相乘）；
* 传播子支持**每道**独立配置（`resonances_config.toml` 的 `channels` 段可逐道覆盖，甚至设成空 `[]` 即恒等 1）。

此外需注意样本配置（split vs 独立文件）与优化器选项：

| 项 | 单文件切片（默认 split） | 独立文件 / 生产配置（`[[p4]]` + `fit.py`） |
|---|---|---|
| 样本 | 同一份四动量切 data/mc 两段 | 可配独立 data / mc / truth 样本文件 |
| `n_repeat` | 无 | MC 可独立放大样本量 |
| 优化器 | L-BFGS-B（`verify` / 快速检查） | Newton-CG / Trust-NCG + 显式 Hessian（`agent/likelihood/fit.py`） |

当仅有单份四动量文件时，默认取同一批事例切段（归一化与份额误差相关）。通过 `case.toml` 的 `[[p4]]` 可分别指定独立的 `data` / `mc` / `truth` 文件（见 `agent/likelihood/build/p4.py`）。

---

## 10. 设计要点汇总

| 模块 | 位置 | 说明 |
|---|---|---|
| 高斯先验 | `likelihood()` | 按 `prior_penalty` 权重启用；中心与 $\sigma$ 来自 `free_params.toml` |
| 独立样本 | `case.toml` (`[[p4]]`) | 分离 data / mc / truth 的四动量来源 |
| 误差估计 | `agent/likelihood/fit.py` | 支持 `jax.hessian` + `scipy` 信任域牛顿法求协方差 |
| 冻结策略 | `free_params.toml` (`fixed`) | 固定参考道幅/相位以消除 §6 规范冗余 |

---

## 附：符号一览

$$\begin{aligned}
V_i(e,k) &= \Bigl[\prod_{j\in\mathcal{P}(i)}f_j\bigl(s_j(e)\bigr)\Bigr]W_i(e,k) &&\text{有效张量（逐道乘线形）}\\
A_R(e,k) &= \sum_{i\in\mathcal{C}_R} g_i\, V_i(e,k) &&\text{族内对道求和}\\
A(e,k) &= \sum_R A_R(e,k) &&\text{族间相干}\\
I(e) &= \sum_{k\in\mathcal{K}} \lvert A(e,k)\rvert^2 &&\text{横向强度}\\
-\ln\mathcal{L} &= -\sum_{d}\ln I + N_d\ln\langle I\rangle_{mc} &&\text{似然}\\
v_i &= \partial(-\ln\mathcal{L})/\partial g_i^* &&\text{Wirtinger 梯度}\\
\partial_{c_i} &= 2\mathrm{Re}\,v_i,\quad \partial_{t_i}=-2\mathrm{Im}\,v_i &&\text{实梯度（耦合）}\\
\partial_{\theta_j} &= 2\mathrm{Re}\sum_e (\partial_{\theta_j}\!\log f_i)\,g_i\,u_{e,i}\,w_e &&\text{实梯度（传播子）}\\
f_R &= F_R/D,\quad f_{\rm total}=\textstyle\sum_R f_R &&\text{份额（分母相干、分子不相干）}
\end{aligned}$$
