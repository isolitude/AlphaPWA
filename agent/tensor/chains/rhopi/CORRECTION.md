# 修正说明：Eq.(46) $u_{\rho'}$ 内层 $\epsilon$ 的缩并矢量

> **适用链**：`rhopi`（例 3，$\psi\to\rho'\pi\to(\phi\pi)\pi\to(K^+K^-)(\pi\pi)$）
> **适用道**：`u_rho_1`、`u_rho_2`
> **结论**：$\rho'\to\phi\pi$ 节点的 $\epsilon$ 张量应缩并**本节点母粒子**的动量 $p_{\rho'}$，
> 历史形式缩并的是 $p_\psi$。修正后与逐节点级联（`helicity_cascade`，**`wn=True`**）只差整体常数：
> 逐事例 $c$ 散布 $5.7\times10^{-14}$ / $6.0\times10^{-14}$，全局残差 $3.9\times10^{-15}$。
>
> **术语**：`*_paper.py` 是参考实现 `Tensor/FUNC.py::_u_rho_{1,2}` 的逐式移植，称"历史形式"。

## 1. 公式

历史形式（`u_rho_1_paper.py`）：

$$
U^\mu = \epsilon^{\mu}{}_{\alpha\beta\gamma}\,p_\psi^\alpha\,\tilde T^{(1)\beta}_{(\rho'3)}\;
        \epsilon^{\gamma\delta\sigma\lambda}\,\boxed{p_{\psi\delta}}\,
        \tilde t^{(1)}_{(\phi4)\sigma}\,\tilde t^{(1)}_{(12)\lambda}
$$

修正版（`u_rho_1.py`）：把方框里的 $p_\psi$ 换成 $p_{\rho'}$。代码上只改一处：
`_einsum` 的第 5 个操作数 `psi_cov = _metric_axis(psi, 1)` → `rho_cov = _metric_axis(rho, 1)`。
外层 $\epsilon$（$\psi\to\rho'\pi$ 节点）本来就缩并 $p_\psi$，不动。

## 2. 为什么这样就是级联

$\epsilon^{\gamma\delta\sigma\lambda}p_{\rho'\delta}$ 在 $\rho'$ 静止系里等于 $m_{\rho'}\,\epsilon^{\gamma0\sigma\lambda}$，
这一步同时做了两件事：

1. 在 $\rho'$ 系里取 $1\otimes1\to1$ 的叉积（逐节点级联的耦合）；
2. 给出一个因子 $m_{\rho'}$。这正是 Chung, PRD 57, 431 (1998) Eq.(64) 的 $W^n$：
   "n = 1 for s + σ + ℓ − J odd"，本节点 $1+0+1-1$ 为奇数。

所以修正版**只**与带 $W^n$ 的级联（`wn=True`）成比例；与 `wn=False` 的级联差 $1/m_{\rho'}$
（逐事例 $c \propto m_{\rho'}^{-1}$，散布 0.67–0.69）。

一般规则：手写协变式只要在每个节点用**该节点母粒子**的动量去缩并 $\epsilon$，就自动带上 $W^n$；
需要 $\epsilon$ 的节点正好是 $n=1$ 的节点，不需要另外乘，乘了反而重复。

## 3. 与以前结论的关系

`analyses/tensor_examples/chains/notes/rhopi.notes.md` 记录过"内层 $\epsilon$ 换成 $p_{\rho'}$：rel 0.294 → 0.362（没改善）"，
并把失配归为"Eq.(46) 中间没有投影算符"（边界 3）。那次换了 $p_{\rho'}$ 却没改善，是因为对照的级联**没有 $W^n$**：
换 $p_{\rho'}$ 引入的 $m_{\rho'}$ 在那边没有对应项，残差反而变大。级联补上 $W^n$ 后，同一个改动就把残差打到 $10^{-14}$，
**不需要**再插投影算符。

## 4. 数值

| | 级联 `wn=False` | 级联 `wn=True` |
|---|---|---|
| 历史形式 `u_rho_1_paper` | c 散布 14，k = +0.57，残差 0.19 | c 散布 12，k = +1.57，残差 0.27 |
| 修正版 `u_rho_1` | c 散布 0.67，**k = −1.000**，残差 0.14 | **c 散布 5.7e-14，残差 3.9e-15** |
| 历史形式 `u_rho_2_paper` | c 散布 18，k = +0.55，残差 0.20 | c 散布 21，k = +1.55，残差 0.27 |
| 修正版 `u_rho_2` | c 散布 0.69，**k = −1.000**，残差 0.14 | **c 散布 6.0e-14，残差 3.9e-15** |

k = d log|c(e)| / d log m(ρ′)；c 是常数时 k = 0。
