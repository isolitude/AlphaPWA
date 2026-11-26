### 这条链是什么

例 6 的 **ρρ** 子分支（$f_J\to\rho\rho$）。这是拆分后的三份 spec 之一。

例 6 原本写成一份 spec，2026-10-21 拆成三份，因为 **A1 是逐道判据**，
拆分时三条子分支状态不同。2026-10-31 起三份都过 A1。

| 项 | 值 |
|---|---|
| spec | `analyses/tensor_examples/specs/ex6_phi4pi_rr.toml` |
| 道数 | 14 |
| A1 | ✅ $f_0$ 4 条 5.9e-15；$f_2$ 10 条 ≤ 9.0e-15 |

### 推导、修正与记账

全部写在**共用的那份**笔记里：
[`ex6_phi4pi.notes.md`](notes/ex6_phi4pi.notes.md)。三条子分支共用同一套拓扑
（$\psi\to\phi f_J$、$f_J\to$ 四个 $\pi$、$\phi\to K^+K^-$），放在一起讲。

那份笔记里有：为什么 $\sigma\sigma$ 精确、$f_0\to\rho\rho$ 为什么必须夹 $\tilde g(p_{f_0})$、
$f_2$ 道 2026-10-31 以前为什么失配（缩并 $P^{(2)}$ 前没升指标；f2s 的级联参照抄成了 ρρ）
以及怎么修的。

### 三份 spec 的状态对照

| spec | 子分支 | 道数 | A1 |
|---|---|---|---|
| `ex6_phi4pi_ss` | $f_J\to\sigma\sigma$ | 14 | ✅ 7.0e-15 |
| `ex6_phi4pi_rr` | $f_J\to\rho\rho$ | 14 | ✅ $f_0$ 5.9e-15；$f_2$ ≤ 9.0e-15 |
| `ex6_phi4pi_f2s` | $f_2\to f_2(1270)\sigma$ | 20 | ✅ 8.7e-15 |

### 公式核对

所有公式均已与 Zou & Bugg 协变张量形式核对一致（细节见共用笔记 [`ex6_phi4pi.notes.md`](notes/ex6_phi4pi.notes.md)）。
