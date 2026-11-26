# 论文 nominal model 的九条 LS 缓存

PRL **131**, 031901 nominal model 的九个 LS 组合按衰变链拆成三份独立 TOML，每份生成自己的脚本和缓存。依据为[论文正文](https://arxiv.org/abs/2210.10346)的 nominal-model 段落（正文页码 5）和补充材料 C 节表 1。原来的 ex9 三波示例保留不变。

|通道|Jᴾ|B 生产顶点 (L,S)|中间态衰变顶点 (l,s)|缓存波数|
|---|---|---|---|---|
|NR(Λ p̄)|1−|(0,0)、(1,1)、(2,2)|(0,1)、(2,1)|3×2=6|
|NR(J/ψ p̄)|1/2−|(0,0)|(1,1/2)、(1,3/2)|1×2=2|
|Pcs → J/ψ Λ|1/2−|(0,0)|(0,1/2)|1×1=1|

|独立配置|缓存文件|形状|
|---|---|---|
|[NR(Λ p̄)](../specs/ex10_b_jpsi_lambda_pbar_nr_lambdapbar.toml)|`b_jpsi_lambda_pbar_nr_lambdapbar_spin.npy`|`(6,N,1,2,2,2,2)`|
|[NR(J/ψ p̄)](../specs/ex10_b_jpsi_lambda_pbar_nr_jpsipbar.toml)|`b_jpsi_lambda_pbar_nr_jpsipbar_spin.npy`|`(2,N,1,2,2,2,2)`|
|[Pcs](../specs/ex10_b_jpsi_lambda_pbar_pcs.toml)|`b_jpsi_lambda_pbar_pcs_spin.npy`|`(1,N,1,2,2,2,2)`|

每种生产与衰变 LS 组合单独占一行，三个缓存均为 `complex128`。每个文件另有自己的 `.npy.json` 记录波顺序和自旋信息。不同文件使用相同输入粒子顺序和共同末态自旋基，后续可在相同自旋槽位上相干组合。

## 独立的外线自旋指标

三个文件统一使用七个轴：`wave,event,B,mup,mum,p,pbar`，即

```python
cache[wave, event, m_B, m_mup, m_mum, m_p, m_pbar]
```

后五轴的长度为 `(1,2,2,2,2)`。B 的初态自旋为零，仍保留长度为 1 的轴；μ+、μ−、p、p̄ 各有两个投影，按 `−1/2,+1/2` 排序。π− 为标量，不单独增加自旋轴。所有中间态（J/ψ、Λ 及配对中间态）的自旋已在振幅内收缩；外线轴保持独立，不展平、不求和。`.npy.json` 的 `cache_axes` 记录完整轴顺序，`flattened: false` 明确存储布局。

这些是共同的 B 静止系 canonical 自旋投影。四条自旋 1/2 外线共有 `2×2×2×2=16` 种分量组合，但缓存没有长度为 16 的合并轴。论文式 (2) 用 Δμ=±1 表示轻子部分，写成 `2(Δμ)×2(p)×2(p̄)=8` 个分量；这里分别保留两条 μ 的完整自旋轴。这里保留的两项是 J/ψ→μ⁺μ⁻ 的末态螺旋度差 Δμ=±1，忽略因 μ 质量而受抑制的 Δμ=0 耦合；不是把 J/ψ 自身的螺旋度限制为 ±1。内部 J/ψ 指标始终完整保留 λψ=−1,0,+1，并通过 Wigner D 矩阵的 `D¹*_{λψ,Δμ}` 收缩；λψ=0 对 Δμ=±1 的衰变振幅一般非零。这与 e⁺e⁻ 直接产生 J/ψ 时沿束流轴的横向极化选择不同，没有引入新的独立物理自由度。局部螺旋度到 canonical 基的旋转会混合 μ 分量，不能任意截取其中一半。

波间线性组合及外线自旋的模平方求和留到似然计算中处理。

## 缓存内容

每行包含该 LS 组合的 CG 系数、Wigner D、内线自旋收缩、共同 canonical 末态自旋对齐，以及固定的 J/ψ、Λ 衰变分析器。势垒因子沿用既有实现留在缓存中，各强衰变/生产顶点固定半径 `d=3 GeV⁻¹`，不引入可拟合的势垒参数。

未显式指定 `barrier_q0` 时，自动按粒子标称质量计算 $q_0$，每个轨道角动量为 $l$ 的顶点乘与 `tf-pwa`（`barrier_factor_norm: true`）一致的归一化因子：

$$
\left(\frac{q}{q_0}\right)^l\sqrt{\frac{P_l(q_0^2d^2)}{P_l(q^2d^2)}},\qquad
P_0(z)=1,\quad P_1(z)=1+z,\quad P_2(z)=9+3z+z^2.
$$

NR(Λ p̄) 的非零生产 L 和衰变 l 的因子分别计算，两者都包含在相应缓存波中。q 从事件实际四动量求得。TOML 中两个 NR 质量取物理区间中点作为固定参考值（与 `tf-pwa` YAML 一致），不是 BW 极点。

J/ψ 顶点（`daughters = ["mum", "mup"]`）保留 Δμ=±1 的两个等耦合，Λ 分析器固定 α=+0.758、φ=−6.5°，采用与 `tf-pwa` 一致的 $H_{+1/2}=1$ 归一化。缓存没有叠加不同 LS 波，没有乘任何 BW 或 NR 线形，也没有执行自由系数组合或强度求和。

## 生成

从仓库根目录运行：

```bash
for tag in nr_lambdapbar nr_jpsipbar pcs; do
  python -m agent.tensor check "analyses/tensor_examples/specs/ex10_b_jpsi_lambda_pbar_${tag}.toml"
  python -m agent.tensor emit "analyses/tensor_examples/specs/ex10_b_jpsi_lambda_pbar_${tag}.toml" \
    --out-dir "/tmp/b_jpsi_nominal_ls_generated/${tag}"
  TENSOR_BACKEND=numpy python "/tmp/b_jpsi_nominal_ls_generated/${tag}/gen_tensor_b_jpsi_lambda_pbar_${tag}_helicity_cascade.py" \
    --momenta /absolute/path/events.npz --out /tmp/b_jpsi_nominal_ls_cache
done
```

NPZ 输入键为 `mup,mum,p,pim,pbar`，每个数组 `(N,4)`，顺序 `(E,px,py,pz)`，单位 GeV。生成器会先转到 B 静止系。

## tf-pwa 对拍与参考配置

[config_b_jpsi_lambda_pbar_nominal_ls.yml](config_b_jpsi_lambda_pbar_nominal_ls.yml) 是专用缓存参考配置：所有中间态为单位线形。比较时关闭粒子线形乘法，每次仅打开一组生产和衰变 LS 耦合，求该波复振幅；保留 tf-pwa 原生势垒及自旋对齐。

对齐第二子粒子参考系、hyperon 归一化（$H_{+1/2}=1$）及标称质量 $q_0$ 势垒归一化后，九条波与原生 `tf-pwa` 的转换因子全部为 `1.0 + 0.0j`（无需任何相位或归一化换算）。在 tf-pwa 的 `model: one` 粒子上将固定参考质量转为 float64，避免 Python 浮点标量被 TensorFlow 隐式降为 float32；未修改 tf-pwa 源码。

1024 个基准事件及其公共旋转、boost 副本共 3072 个事件，三个文件的九波逐事件复振幅均直接通过；最大相对 L2 误差约 `3.15×10⁻¹⁴`，最大绝对差除以对应波的样本峰值约 `1.77×10⁻¹³`。

在同时包含 `tf-pwa` 与本仓库的环境中，可直接将生成的 `.npy` 缓存与 `config_b_jpsi_lambda_pbar_nominal_ls.yml` 加载出的单波复振幅逐事件对拍验证。该项结果确认 nominal model 的 LS 缓存与固定势垒；不包含后续线形和似然实现。
