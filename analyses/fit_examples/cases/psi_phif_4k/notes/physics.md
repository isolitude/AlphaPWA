# `psi_phif_4k`：本 case 特有的是什么

> 通用要求见 `gen_llm/templates/likelihood_requirements.md`。
>
> 本 case 为 **φf_J 7 族物理模型**：包含 3 个 $f_0$ 与 4 个 $f_2$ 共振族及其完整振幅结构。

## 1. 七个族，全部是「φ × f_J」两级传播子

末态 `K⁺K⁻K⁺K⁻`（四个 K，不是 K K̄ π π）。**每个族**都是

```
V_i(e,k) = BW_phi(s_phi) · f_R(s_f) · W_i(e,k)
```

* `BW_phi`：φ 的 BW，`s_phi = m²(Kp + Km)`，`mass=1.02, width=0.004`，**两个族都一样**（7 个族完全相同）；
* `f_R`：本族共振的线形，`s_f = m²(Kp2 + Km2)`。

⚠️ **顺序是 φ 在前、f 在后**。
乘积可交换所以数值上无所谓，但注释里要写清哪个是哪个。

⚠️ **两个传播子用不同的 `s`，这是整个 case 最容易写错的一处**：

```
phi : s = m²(Kp + Km)      ← 内层那对 K，φ 极点在这里
R   : s = m²(Pip + Pim)    ← 外层那对 K，f_J 极点在**另一个** s 上
```

写成一个 `s` 会让 `L` 从 11467 掉到 7948（**24%**），而**所有内部自洽
检查仍然通过** —— 因为"用错 s"是一个自洽的、只是物理不对的模型。
它只在跟基准比 `L`/`grad` 时暴露，所以别跳过 A 组检查。

（这个坑是建 case 时真踩到的：`case.py` 的 `infer_resonance_node` 面对
`ψ → φ + f₂`（两个 daughter 都不在末态）会取**第一个**，即 `phi`，
于是 f 的线形被算在 s_φ 上。`case.toml` 里给每个族显式写了 `node = "f2"`。）

## 2. 三个族用**非 BW 线形** —— 这是本 case 的核心难点

| 族 | 线形 | 参数 |
|---|---|---|
| `ex8_phif0_980` | `flatte980` | `(mass, g_pipi, rg)` |
| `ex8_phif2_1270` | `flatte1270` | `(mass, width)` |
| 其余 5 个 | `BW` | `(mass, width)` |

`flatte980` 的三参数形式：

```
g_kk  = rg * g_pipi
rho_kk   = sqrt(|1 - 4 m_K² / s|)
rho_pipi = sqrt(|1 - 4 m_π² / s|)
f = 1 / ((m² - s) - i·(g_pipi·rho_pipi + g_kk·rho_kk))
```

⚠️ **参数名是 `g_pipi`（不是 `g_kk`）。** `flatte980(m, g_pipi, rg, Sbc)`
以 **`g_pipi` 为形参**，函数内部再算 `g_kk = rg * g_pipi`（所以配置里那个
0.1068 是 **g_pipi**）。照抄简报 §4 的 `x[i]`，不要按名字猜。

`flatte1270` 是 D 波 Blatt-Weisskopf 修正的 Flatté，公式见
`agent.likelihood.formulas.propagators.flatte1270`（直接调用，不要重写）。

## 3. 道数：2（f₀ 族）+ 5（f₂ 族）

f₀ 族每个 2 条道（`phif001` l=0,s=1 / `phif021` l=2,s=1），
f₂ 族每个 5 条道（`(0,1) (2,1) (2,2) (2,3) (4,3)`）。

**7 个族共用 2 份 spec**：3 个 f₀ 族都用 `ex8_phif0_4k`（同一份张量），
4 个 f₂ 族都用 `ex8_phif2_4k`。所以张量文件只有 2 组，但族有 7 个 ——
**同一个张量会被多个族引用，各乘自己的耦合**。

这一点最容易写错成"7 个族 → 7 组张量"。简报 §3 的表里每个族都列出它用的
张量文件名，照那个填。

## 4. 为什么 f₀ 族的张量与 f₀ 衰变成什么**无关**

`phif0` 内核的两条道完全**不读** f₀ 的末态（f₀ 自旋 0，只贡献标量）：

```python
def phif001(psi, phi, f2, Kp, Km, Pip, Pim):
    return _metric_axis(T1_cov(phi, Kp, Km), 1)      # 只用到 phi 的动量
```

所以把 f₀ 的末态从 ππ 换成 KK，**张量逐位相同**，变的只是算 `s_f` 时用哪两个
动量。这也是为什么本 case 可以直接复用 `agent/tensor/chains/phif0/`。

f₂ 族不同：`T2_cov(f2, Pip, Pim)` **确实**读 f₂ 的两个末态，但那是纯运动学
构造（不含粒子身份），传 KK 的动量就得到 f₂→KK 的张量。

## 5. 不做「相同传播子的道合并」—— 这是刻意的

也可以把共享线形的道归成组（`f0_bw` / `f2_bw`），用 `np.stack` + 一次
`dplex_deinsum` 批量算（见 `agent/likelihood/docs/math.md` §4 的 ℓ 指标求和性能优化）。

本流程**不要求**这个合并：按 `design.md`，逐族逐道写死，族内逐道乘耦合再
相干求和。两者数学等价 —— 合并只是把"族内道"这个循环向量化。

⚠️ 不要为了向量化而写 `np.stack`，那样会引入 `n_states` 广播这层间接，
与"显式写死"的目标相反。验证器不看这个。

## 6. 份额罚项与高斯先验都是开着的

`total_frac = 1.1, lambda_tfc = 1000` 与 13 条高斯先验（中心是 PDG 值）都已
写进 `case.toml` 的 `[penalties]`，简报 §7 列出了权重。两项都**必须**写进
`likelihood`；份额用 mc 那批事例（复用主似然的逐族振幅）。

## 7. 参数规模

7 个族 × (传播子参数 + 道数 × 2 耦合)。f₀(980) 有 3 个线形参数
（`mass/g_pipi/rg`），其余各族 2 个。总共约
`7 组传播子(2+3+2+2+2+2+2=15) + (3×2 + 4×5) 道 × 2 = 15 + 52 = 67` 个
参数（具体数字见简报 §1，以简报为准）。
