r"""chain.name = "ex6_phi4pi" —— $\psi(2S)\to\phi\pi^+\pi^-\pi^+\pi^-\to K^+K^-\pi^+\pi^-\pi^+\pi^-$。

文档 624–795 行，例 6。

末态编号照文档：$K^+\to1$、$K^-\to2$、$\pi^+\to3$、$\pi^-\to4$、$\pi^+\to5$、
$\pi^-\to6$。$f_J$ 来自 $\pi^+\pi^-\pi^+\pi^-$，$\phi$ 来自 $K^+K^-$。

## 三条子分支（全部实现，48 条道）

| 子分支 | 文档行 | 道数 | A1（螺度 vs 级联） |
|---|---|---|---|
| $f_J\to\sigma\sigma$ | 630–674 | 14 | ✅ ~7e-15 |
| $f_J\to\rho\rho$ | 676–730 | 14 | ✅ ~6e-15 |
| $f_2\to f_2(1270)\sigma$ | 732–775 | 20 | ✅ ~5e-15 |

## σσ

$\sigma$ 是**标量**，所以文档的

$$
T^{(f_2)\mu\nu}_{(\sigma\sigma)}
=\tilde t^{(2)\mu\nu}_{(\sigma_{34}\sigma_{56})}f^{(\sigma)}_{(34)}f^{(\sigma)}_{(56)}
+(\text{另一配对})
$$

每一项就是一个普通的**两体** $J=2$ 算符：
`T2_ss(frame, a1, a2, b1, b2) = T2_cov(frame, a1+a2, b1+b2)`。

## ρρ 与 f₂(1270)σ

$$
T^{(f_2)}_{\mu\nu(\rho\rho)}=P^{(2)}_{\mu\nu}{}^{\alpha\beta}(p_{f_2})
\Bigl[\tilde t^{(1)}_{(34)\alpha}\tilde t^{(1)}_{(56)\beta}+\cdots\Bigr],
\qquad
T^{(f_2)}_{\mu\nu(f_2\sigma)}=P^{(2)}_{\mu\nu}{}^{\alpha\beta}(p_{f_2})
\Bigl[\tilde t^{(2)}_{(34)\alpha\beta}+\tilde t^{(2)}_{(56)\alpha\beta}\Bigr]
$$

（`kernels/covariant.py::T2_rr` / `T2_f2s` / `T2_f2s_one`。）

**2026-10-31 修正**：两个原语以前直接缩并 `P2` 与下指标的 $\tilde t$，少了两个度规因子。
$f_2$ 静止时负号抵消、结果恰好对；$f_2$ 运动时不协变，A1 失配 0.35–1.08。以前把它归为
"无迹化参考系"并认为正确写法"还没推出来"，是错的。升指标后 A1 到机器精度。

f₂(1270)σ 的每条文档道是两种指派（哪一对 π 是 $f_2(1270)$）的等权和。级联一条道只对应
一棵树，所以每条文档道拆成两条单指派道：`_f34`/`_f56`（配对 (34)(56)）、
`_f36`/`_f45`（配对 (36)(45)），拟合时两者耦合相等即还原文档写法。

详见 `analyses/tensor_examples/chains/notes/ex6_phi4pi.notes.md`。
"""
