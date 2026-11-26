# K\*₅(5⁻) 的手写协变张量：推导与验证

> **适用道**：`u_kst5_1`、`u_kst5_2`（[`u_kst5_1.py`](u_kst5_1.py)、[`u_kst5_2.py`](u_kst5_2.py)）
> **spec**：[`analyses/tensor_examples/specs/ex5_kst5.toml`](../../../../analyses/tensor_examples/specs/ex5_kst5.toml)
>
> 论文 431–623 行只给到 $K^*_2$。本式是按论文的协变 LS 规则自行推导的，
> 与逐节点级联（`helicity_cascade`，`wn=True`）逐事例一致到 $1.4\times10^{-14}$ 以内。

## 1. 拓扑与 (l,s)

$\psi(1^-)\to K^*_5(5^-)\,\pi$，$K^*_5\to\phi(1^-)\,\pi$，$\phi\to K^+K^-$。
粒子编号 $K^+=1,K^-=2,\pi^+=3,\pi^-=4$。

| 节点 | 衰变 | $(l,s)$ | 理由 |
|---|---|---|---|
| 顶层 | $\psi\to K^*_5\pi$ | $(5,5)$ | $P$：$l$ 奇；三角：$\lvert l-5\rvert\le1$ ⇒ $l=5$ |
| $K^*_5$ | $K^*_5\to\phi\pi$ | $(5,1)$ | $P$：$l$ 奇；三角：$\lvert l-1\rvert\le5\le l+1$ ⇒ $l=5$ |
| $\phi$ | $\phi\to KK$ | $(1,0)$ | |

每个节点只有一组 $(l,s)$，所以每条道的协变式是唯一的（差一个常数）。

## 2. 两个顶点

记 $\tilde t^{(l)}_{(bc)}$ 为母粒子 $a$ 系里的轨道张量（`t_l(l, a, b, c)`，论文 Eq.258），
$\epsilon$ 为全反对称张量，$\psi^\mu$、$\phi^{\mu_1\cdots\mu_5}$、$e^\mu$ 分别是
$\psi$、$K^*_5$、$\phi$ 的极化。

**顶层 $1\otimes5\to$ 标量，$l=5$。** 两个秩 5 的对称无迹张量（$\phi$ 与 $\tilde T^{(5)}$）
缩掉 4 对指标后剩一个秩 2 张量。宇称要求它的反对称部分，与 $\psi^\mu$ 配成
标量只能经 $\epsilon\cdot p_\psi$：

$$
\mathcal A_{\rm top}=\epsilon_{\mu\nu\lambda\sigma}\,\psi^\mu p_\psi^\sigma\,
\tilde T^{(5)\nu ABCD}_{(K^*_5\pi)}\,\phi^{*\lambda}{}_{ABCD}
$$

这与例 2 的 $U_{K^*_5}$（`ex2_kkpi0_kstar5`）顶层结构相同。

**$K^*_5$ 节点 $5\otimes1\to5$，$l=5$。** 在 $K^*_5$ 静止系里，自旋 5 的
$l=5,s=1$ 组合是 $\epsilon_{ijk}e_j\,t^{(5)}_{k\cdots}$ 再对 5 个指标对称化
（$5\otimes1$ 的 $J=4$ 是 $e\cdot t$，$J=6$ 是 $e\otimes t$ 的对称无迹部分，
$J=5$ 只剩带 $\epsilon$ 的这一项）。协变化时把 $\epsilon_{ijk}$ 写成
$\epsilon_{\lambda\beta\gamma\delta}p^\beta_{K^*}$：

$$
Y_{\lambda ABCD}=\mathrm{Sym}_{\lambda ABCD}\Big[
w_{\lambda\gamma}\,\tilde t^{(5)\gamma}_{(\phi\pi)\,ABCD}\Big],\qquad
w_{\lambda\gamma}=\epsilon_{\lambda\beta\gamma\delta}\,p_{K^*}^\beta\,e^\delta
$$

**$\phi$ 节点**：对 $\phi$ 极化求和后 $e^\delta\to\tilde t^{(1)\delta}_{(12)}$
（$\tilde g(p_\phi)$ 作用在已与 $p_\phi$ 正交的 $\tilde t^{(1)}$ 上不改变它）。

## 3. 为什么不需要 $P^{(5)}$

此前的尝试（`archive/docs_superseded/RESULTS_kst5.md` §4）认为必须构造秩 10 的
$P^{(5)}(p_{K^*})$。其实不需要，因为 $\mathrm{Sym}[w\,\tilde t]$ 本身已经是
$K^*$ 系的自旋 5：

* **对称**：按定义。
* **与 $p_{K^*}$ 正交**：$w$ 的两个指标都被 $\epsilon\cdot p_{K^*}$ 保证正交，
  $\tilde t^{(5)}$ 的指标由 $\tilde g(p_{K^*})$ 保证正交。
* **无迹**：对称化后任取一对指标求迹，只有三类项：
  1. 两个指标都在 $\tilde t$ 上：$\tilde t$ 无迹，为 0；
  2. 一个在 $w$ 的自由指标、一个在 $\tilde t$ 上：得 $w_{A\gamma}\tilde t^{\gamma A\cdots}$，
     $w$ 反对称、$\tilde t$ 对称，为 0；
  3. 不存在两个都在 $w$ 上的情况（$w$ 只有一个自由指标）。

所以 $P^{(5)}Y=Y$。顶层张量与 $Y$ 缩并时也不必再投影：$Y$ 已在 $P^{(5)}$ 的像空间里。

历史尝试失败的原因：C1/C2 没有 $\epsilon\cdot p_{K^*}\cdot e$ 这一步，只有轨道张量，
相当于 $s=0$；另外**不做对称化**也不对（测试里的负对照，rel ≈ 0.36–0.55）。

## 4. 完整公式

$$
U^\mu=\epsilon^{\mu\nu\lambda\sigma}p_{\psi\sigma}\,M_{\nu\lambda},\qquad
M_{\nu\lambda}=\tilde T^{(5)}_{(K^*_5\pi)\,\nu}{}^{ABCD}\,Y_{\lambda ABCD}
$$

被对称化的张量对后 4 个指标已经对称，所以 5 指标全对称化等于"把 $\lambda$ 轮流放到
5 个位置上取平均"。再利用 $\tilde T$ 的对称性，

$$
M_{\nu\lambda}=\tfrac15\Big[
\tilde T_\nu{}^{ABCD}\,w_{\lambda\gamma}\,\tilde t^{\gamma}{}_{ABCD}
+4\,\tilde T_\nu{}^{ABCD}\,w_{A\gamma}\,\tilde t^{\gamma}{}_{\lambda BCD}\Big]
$$

道函数就是这两项 einsum，不物化秩 5 的 $Y$。两条道：

| 道 | $K^*_5$ | 顶层旁观者 | $K^*_5$ 内的 π |
|---|---|---|---|
| `u_kst5_1` | (1,2,4) | $\pi^+$ | $\pi^-$ |
| `u_kst5_2` | (1,2,3) | $\pi^-$ | $\pi^+$ |

指标高度：`t_l` 返回全协变；$p$ 是逆变（四动量本身）；$\epsilon$ 用 `leci_four()`（协变）
与 `_leci_con()`（逆变）；输出 $U^\mu$ 逆变，与 kstpi 其它道一致。

## 5. 与级联的关系：$W^n$

$\epsilon_{\lambda\beta\gamma\delta}p^\beta_{K^*}$ 在 $K^*$ 静止系里等于
$m_{K^*}\epsilon_{\lambda0\gamma\delta}$，所以本式在 $K^*$ 节点自带一个 $m_{K^*}$，
正是 Chung PRD 57, 431 Eq.(64) 的 $W^n$：

| 节点 | $s+\sigma+l-J$ | $n$ | 协变式里的来源 |
|---|---|---|---|
| 顶层 | $5+0+5-1=9$ | 1 | $\epsilon\cdot p_\psi$（$m_\psi$ 为常数） |
| $K^*_5$ | $1+0+5-5=1$ | 1 | $\epsilon\cdot p_{K^*}$（$m_{K^*}$ 逐事例变） |
| $\phi$ | $0+0+1-1=0$ | 0 | 无 $\epsilon$ |

因此与级联对拍必须用 `wn=True`；`wn=False` 时逐事例比值正好 ∝ $m_{K^*}$。

## 6. 验证结果（$m_{K^*}$ 取 1.3–3.3 GeV 六档）

| 检验 | 结果 |
|---|---|
| A1：级联（`wn=True`）vs $c\cdot\epsilon_A U$ | rel ≤ 1.4e-14，两道 $c$ 相同且为实（$c\approx-105/2^{15}$） |
| 负对照：`wn=False` | rel ≈ 0.05–0.16；乘 $m_{K^*}$ 后回到 1e-15 |
| 负对照：不对称化 | rel ≈ 0.36–0.55 |
| $Y$ 对称 / 无迹 / 与 $p_{K^*}$ 正交 | ≤ 1e-12 |
| 两项缩并 vs 显式 120 置换对称化 | ≤ 1e-12 |
| π⁺↔π⁻ 对调：`u_kst5_1(p) == u_kst5_2(swap p)` | ≤ 1e-12 |
| emit 出的 cartesian 脚本 vs 内核直算 | ≤ 1e-12 |

两道的 $c$ 相同，说明两条道之间没有额外的相对符号，可以直接共用一个耦合
（与 `ex5_kst2` 的 `_1`/`_2` 一样）。

## 7. 使用注意

`analyses/tensor_examples/specs/ex5_kst5.toml` 声明了手写协变与级联表象，道名与本目录一致。
注意：

* 与带 $W^n$ 的 `helicity_cascade` 仅差整体实常数；
* 每事例在中间步骤有秩 5 的张量（1024 分量），emit 脚本按 `--batch` 分批，内存不是问题。
