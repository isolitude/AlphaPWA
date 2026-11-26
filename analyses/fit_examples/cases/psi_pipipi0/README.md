# case `psi_pipipi0`

ψ(2S)→π⁺π⁻π⁰：ρ/ρ₃/ρ₅ 三族相干

> 本文件由 `python -m agent.likelihood.build.case build <case> --only readme` 生成。人手写的输入在 `case.toml`；实测事实在 `tensors/index.toml`。

## 共振族（相干求和）

| 族 | spec | 道数 | 复耦合 | m (GeV) | Γ (GeV) | 传播子 |
|---|---|---|---|---|---|---|
| `ex1_rho` | `ex1_pipipi0_rho` | 3 | 3 | 0.775 | 0.149 | BW |
| `ex1_rho3` | `ex1_pipipi0_rho3` | 3 | 3 | 1.69 | 0.19 | BW |
| `ex1_rho5` | `ex1_pipipi0_rho5` | 3 | 3 | 2.35 | 0.32 | BW |

合计 **9 道 -> 9 个复耦合**（18 个实参，每道 `g = const + i·theta`）。

## 四动量（tf-pwa 相空间）

布局 `x,y,z,E`，键 `Pip1, Pim2, Pi0`。data / mc / truth 可以用**不同的文件**（各自的事例数与 seed），这里是实际用到的每一份。

| roles | 文件 | 事例数 | seed | 生成器 | 守恒(rel) | 在壳 max | 最紧阈值余量 |
|---|---|---|---|---|---|---|---|
| data,mc,truth | `data/momenta.npz` | 20000 | 1 | `tf_pwa.phasespace.generate_phsp` | 5.23e-15 | 1.06e-14 | 2.81e-03 |

余量为正是**必要条件**：`Qabc` 变负会让 `B1/B2` 的 `sqrt` 出 NaN。

## 张量 cache

| spec | source | roles | 表象 | 形状 | dtype | max abs | 生成 |
|---|---|---|---|---|---|---|---|
| `ex1_pipipi0_rho` | `default` | data,mc,truth | `cartesian` | `[3, 20000, 3]` | `float64` | 28.5 | 0.96 s |
| `ex1_pipipi0_rho` | `default` | data,mc,truth | `helicity_cascade` | `[3, 20000, 3]` | `complex128` | 1.37 | 2.06 s |
| `ex1_pipipi0_rho3` | `default` | data,mc,truth | `cartesian` | `[3, 20000, 3]` | `float64` | 2.74e+04 | 1.20 s |
| `ex1_pipipi0_rho3` | `default` | data,mc,truth | `helicity_cascade` | `[3, 20000, 3]` | `complex128` | 249 | 2.10 s |
| `ex1_pipipi0_rho5` | `default` | data,mc,truth | `cartesian` | `[3, 20000, 3]` | `float64` | 2.43e+08 | 2.19 s |
| `ex1_pipipi0_rho5` | `default` | data,mc,truth | `helicity_cascade` | `[3, 20000, 3]` | `complex128` | 4.58e+05 | 2.22 s |

槽位语义是**承重约定**：协变侧末轴 = `(x, y, z)`，级联侧末轴 = `(λ=+1, 0, -1)`。横向强度取 `(x,y)` 与 `(±1)`，两边由 `W = EPS_A · T` 联系。

### 跨表象标定

`c_i` 定义为 `W_i = c_i · C_i`（协变侧经 `EPS_A` 后与级联侧比较）。残差 ~1e-15 说明两份 cache 是**同一振幅**、只差逐道复常数；残差大说明形状不同（真问题）。

⚠️ 这一节是**cache 构建期**的事实记录，只给 `verify_math` 的张量层检查用。likelihood **不读 `index.toml`、不乘 `c_i`**：拿到 cache 只做逐道归一化（`math.md` §4.1）。

| 族 | max_rel | 结论 |
|---|---|---|
| `ex1_rho` | 1.67e-07 | 只差常数（~1e-7：中间态离壳） |
| `ex1_rho3` | 9.15e-08 | 只差常数（~1e-7：中间态离壳） |
| `ex1_rho5` | 1.15e-07 | 只差常数（~1e-7：中间态离壳） |

## 参数表

`params/free_params.toml`：24 项，其中 0 项冻结。
初值是 `coupling_scale = 0.1` 下的**随机相位**，不是拟合结果。

`params/resonances_config.toml`：只写传播子（质量/宽度先冻结）。

## 似然测试结果

设备 `cpu:0`，jax 0.11.1（x64=True）。

| 表象 | 值+梯度 (s) | 事例/秒 |
|---|---|---|
| `cartesian` | 4.42e-03 | 9.04e+06 |
| `helicity_cascade` | 4.39e-03 | 9.11e+06 |

| 表象 | grad vs FD | HVP vs FD |
|---|---|---|
| `cartesian` | 2.0e-09 | 1.4e-09 |
| `helicity_cascade` | 1.5e-09 | 4.6e-10 |

## 重跑

```bash
# cwd = 仓库根（含 agent/ 的目录）
python -m agent.likelihood.build.case build analyses/fit_examples/cases/psi_pipipi0
python -m agent.likelihood.verify.verify_impl analyses/fit_examples/cases/psi_pipipi0/likelihood.py analyses/fit_examples/cases/psi_pipipi0 --basis both
```

