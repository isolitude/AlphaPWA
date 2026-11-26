### 这条链是什么

例 5 `ψ→K⁺π⁻K⁻π⁺` 的 **K\*₅(5⁻)** 部分。论文 431–623 行只给到 K\*₂，
这两条道的协变式是自行推导的，推导、唯一性论证与验证结果见
[`KST5_DERIVATION.md`](../../../agent/tensor/chains/kstpi/KST5_DERIVATION.md)。

$$
U^\mu=\epsilon^{\mu\nu\lambda\sigma}p_{\psi\sigma}\,
\tilde T^{(5)}_{(K^*_5\pi)\,\nu}{}^{ABCD}\,
\mathrm{Sym}_{\lambda ABCD}\Big[\epsilon_{\lambda\beta\gamma\delta}p^\beta_{K^*}
\tilde t^{(1)\delta}_{(12)}\,\tilde t^{(5)\gamma}_{(\phi\pi)\,ABCD}\Big]
$$

### ⚠️ A1 要用 `wn=True`

内层的 $\epsilon\cdot p_{K^*}$ 在 $K^*$ 静止系里带出一个 $m_{K^*}$，
即 Chung Eq.(64) 的 $W^n$（$K^*$ 节点 $n=1$）。与 `wn=False` 的级联比，
逐事例比值 ∝ $m_{K^*}$；`wn=True` 时两道共用一个实常数（≈ $-105/2^{15}$），rel ≤ 1.4e-14。

### 验收

运动学里 $m_{K^*}$ 取 1.3–3.3 GeV 六档下验证（否则 `wn` 的差别会被整体常数吸收），
A1 与对称/无迹/正交检查均 ≤ 1.4e-14。
