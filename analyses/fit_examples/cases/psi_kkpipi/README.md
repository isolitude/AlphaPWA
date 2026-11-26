# case `psi_kkpipi`

ψ→K⁺K⁻π⁺π⁻：ρ′/b₁/K*₀/K*₂ 四族相干

> 本文件由 `python -m agent.likelihood.build.case build <case> --only readme` 生成。人手写的输入在 `case.toml`；实测事实在 `tensors/index.toml`。

## 共振族（相干求和）

| 族 | spec | 道数 | 复耦合 | m (GeV) | Γ (GeV) | 传播子 |
|---|---|---|---|---|---|---|
| `ex3_rhopi` | `ex3_rhopi` | 2 | 2 | 1.46 | 0.31 | BW |
| `ex3_b1pi` | `ex3_b1pi` | 8 | 8 | 1.23 | 0.142 | BW |
| `ex5_kst0` | `ex5_kst0` | 2 | 2 | 1.43 | 0.29 | BW |
| `ex5_kst2` | `ex5_kst2` | 8 | 8 | 1.43 | 0.109 | BW |

合计 **20 道 -> 20 个复耦合**（40 个实参，每道 `g = const + i·theta`）。

## 四动量（tf-pwa 相空间）

布局 `x,y,z,E`，键 `Kp, Km, Pip, Pim`。data / mc / truth 可以用**不同的文件**（各自的事例数与 seed），这里是实际用到的每一份。

| roles | 文件 | 事例数 | seed | 生成器 | 守恒(rel) | 在壳 max | 最紧阈值余量 |
|---|---|---|---|---|---|---|---|
| data,mc,truth | `data/momenta.npz` | 20000 | 0 | `tf_pwa.phasespace.generate_phsp` | 4.80e-15 | 7.63e-15 | 7.93e-04 |

余量为正是**必要条件**：`Qabc` 变负会让 `B1/B2` 的 `sqrt` 出 NaN。

## 张量 cache

| spec | source | roles | 表象 | 形状 | dtype | max abs | 生成 |
|---|---|---|---|---|---|---|---|
| `ex3_rhopi` | `default` | data,mc,truth | `cartesian` | `[2, 20000, 3]` | `float64` | 227 | 1.04 s |
| `ex3_rhopi` | `default` | data,mc,truth | `helicity_cascade` | `[2, 20000, 3]` | `complex128` | 14.1 | 1.88 s |
| `ex3_b1pi` | `default` | data,mc,truth | `cartesian` | `[8, 20000, 3]` | `float64` | 257 | 1.18 s |
| `ex3_b1pi` | `default` | data,mc,truth | `helicity_cascade` | `[8, 20000, 3]` | `complex128` | 11.7 | 3.71 s |
| `ex5_kst0` | `default` | data,mc,truth | `cartesian` | `[2, 20000, 3]` | `float64` | 25.6 | 0.90 s |
| `ex5_kst0` | `default` | data,mc,truth | `helicity_cascade` | `[2, 20000, 3]` | `complex128` | 3.19 | 1.81 s |
| `ex5_kst2` | `default` | data,mc,truth | `cartesian` | `[8, 20000, 3]` | `float64` | 9.67e+03 | 1.61 s |
| `ex5_kst2` | `default` | data,mc,truth | `helicity_cascade` | `[8, 20000, 3]` | `complex128` | 187 | 3.93 s |

槽位语义是**承重约定**：协变侧末轴 = `(x, y, z)`，级联侧末轴 = `(λ=+1, 0, -1)`。横向强度取 `(x,y)` 与 `(±1)`，两边由 `W = EPS_A · T` 联系。

### 跨表象标定

`c_i` 定义为 `W_i = c_i · C_i`（协变侧经 `EPS_A` 后与级联侧比较）。残差 ~1e-15 说明两份 cache 是**同一振幅**、只差逐道复常数；残差大说明形状不同（真问题）。

⚠️ 这一节是**cache 构建期**的事实记录，只给 `verify_math` 的张量层检查用。likelihood **不读 `index.toml`、不乘 `c_i`**：拿到 cache 只做逐道归一化（`math.md` §4.1）。

| 族 | max_rel | 结论 |
|---|---|---|
| `ex3_rhopi` | 1.06e-07 | 只差常数（~1e-7：中间态离壳） |
| `ex3_b1pi` | 1.20e-07 | 只差常数（~1e-7：中间态离壳） |
| `ex5_kst0` | 1.29e-07 | 只差常数（~1e-7：中间态离壳） |
| `ex5_kst2` | 1.13e-07 | 只差常数（~1e-7：中间态离壳） |

## 参数表

`params/free_params.toml`：50 项，其中 2 项冻结。
初值是 `coupling_scale = 0.1` 下的**随机相位**，不是拟合结果。

`params/resonances_config.toml`：只写传播子（质量/宽度先冻结）。

## 似然测试结果

设备 `cpu:0`，jax 0.11.1（x64=True）。

| 表象 | 值+梯度 (s) | 事例/秒 |
|---|---|---|
| `cartesian` | 1.40e-02 | 2.85e+06 |
| `helicity_cascade` | 1.37e-02 | 2.92e+06 |

| 表象 | grad vs FD | HVP vs FD |
|---|---|---|
| `cartesian` | 7.1e-10 | 6.2e-10 |
| `helicity_cascade` | 1.1e-10 | 1.2e-10 |

## 重跑

```bash
# cwd = 仓库根（含 agent/ 的目录）
python -m agent.likelihood.build.case build analyses/fit_examples/cases/psi_kkpipi
python -m agent.likelihood.verify.verify_impl analyses/fit_examples/cases/psi_kkpipi/likelihood.py analyses/fit_examples/cases/psi_kkpipi --basis both
```

