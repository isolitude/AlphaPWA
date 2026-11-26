# case `psi_phi4pi`

ψ(2S)→φπ⁺π⁻π⁺π⁻：σ 交换 / ρρ / f₂σ 三子分支

> 本文件由 `python -m agent.likelihood.build.case build <case> --only readme` 生成。人手写的输入在 `case.toml`；实测事实在 `tensors/index.toml`。

## 共振族（相干求和）

| 族 | spec | 道数 | 复耦合 | m (GeV) | Γ (GeV) | 传播子 |
|---|---|---|---|---|---|---|
| `ex6_ss` | `ex6_phi4pi_ss` | 14 | 14 | 1.019 | 0.0042 | BW |
| `ex6_rr` | `ex6_phi4pi_rr` | 14 | 14 | 1.275 | 0.186 | BW |
| `ex6_f2s` | `ex6_phi4pi_f2s` | 20 | 10 | 1.275 | 0.186 | BW |

合计 **48 道 -> 38 个复耦合**（76 个实参，每道 `g = const + i·theta`）。

`tie` 的跟随道乘领头道的 `g`（见 `case.toml`），不单独计耦合。

## 四动量（tf-pwa 相空间）

布局 `x,y,z,E`，键 `Kp, Km, Pip, Pim, Pip2, Pim2`。data / mc / truth 可以用**不同的文件**（各自的事例数与 seed），这里是实际用到的每一份。

| roles | 文件 | 事例数 | seed | 生成器 | 守恒(rel) | 在壳 max | 最紧阈值余量 |
|---|---|---|---|---|---|---|---|
| data,mc,truth | `data/momenta.npz` | 5000 | 4 | `tf_pwa.phasespace.generate_phsp` | 1.48e-15 | 5.08e-15 | 3.57e-04 |

余量为正是**必要条件**：`Qabc` 变负会让 `B1/B2` 的 `sqrt` 出 NaN。

## 张量 cache

| spec | source | roles | 表象 | 形状 | dtype | max abs | 生成 |
|---|---|---|---|---|---|---|---|
| `ex6_phi4pi_ss` | `default` | data,mc,truth | `cartesian` | `[14, 5000, 3]` | `float64` | 1.94e+04 | 4.99 s |
| `ex6_phi4pi_ss` | `default` | data,mc,truth | `helicity_cascade` | `[14, 5000, 3]` | `complex128` | 389 | 10.24 s |
| `ex6_phi4pi_rr` | `default` | data,mc,truth | `cartesian` | `[14, 5000, 3]` | `float64` | 1.01e+04 | 5.47 s |
| `ex6_phi4pi_rr` | `default` | data,mc,truth | `helicity_cascade` | `[14, 5000, 3]` | `complex128` | 53 | 10.84 s |
| `ex6_phi4pi_f2s` | `default` | data,mc,truth | `cartesian` | `[20, 5000, 3]` | `float64` | 1.55e+04 | 6.54 s |
| `ex6_phi4pi_f2s` | `default` | data,mc,truth | `helicity_cascade` | `[20, 5000, 3]` | `complex128` | 139 | 15.60 s |

槽位语义是**承重约定**：协变侧末轴 = `(x, y, z)`，级联侧末轴 = `(λ=+1, 0, -1)`。横向强度取 `(x,y)` 与 `(±1)`，两边由 `W = EPS_A · T` 联系。

### 跨表象标定

`c_i` 定义为 `W_i = c_i · C_i`（协变侧经 `EPS_A` 后与级联侧比较）。残差 ~1e-15 说明两份 cache 是**同一振幅**、只差逐道复常数；残差大说明形状不同（真问题）。

⚠️ 这一节是**cache 构建期**的事实记录，只给 `verify_math` 的张量层检查用。likelihood **不读 `index.toml`、不乘 `c_i`**：拿到 cache 只做逐道归一化（`math.md` §4.1）。

| 族 | max_rel | 结论 |
|---|---|---|
| `ex6_ss` | 1.13e-07 | 只差常数（~1e-7：中间态离壳） |
| `ex6_rr` | 9.59e-08 | 只差常数（~1e-7：中间态离壳） |
| `ex6_f2s` | 1.11e-07 | 只差常数（~1e-7：中间态离壳） |

## 参数表

`params/free_params.toml`：82 项，其中 0 项冻结。
初值是 `coupling_scale = 0.1` 下的**随机相位**，不是拟合结果。

`params/resonances_config.toml`：只写传播子（质量/宽度先冻结）。

## 似然测试结果

设备 `cpu:0`，jax 0.11.1（x64=True）。

| 表象 | 值+梯度 (s) | 事例/秒 |
|---|---|---|
| `cartesian` | 6.13e-03 | 1.63e+06 |
| `helicity_cascade` | 5.89e-03 | 1.7e+06 |

| 表象 | grad vs FD | HVP vs FD |
|---|---|---|
| `cartesian` | 5.4e-08 | 1.9e-07 |
| `helicity_cascade` | 7.1e-08 | 2.9e-06 |

## 重跑

```bash
# cwd = 仓库根（含 agent/ 的目录）
python -m agent.likelihood.build.case build analyses/fit_examples/cases/psi_phi4pi
python -m agent.likelihood.verify.verify_impl analyses/fit_examples/cases/psi_phi4pi/likelihood.py analyses/fit_examples/cases/psi_phi4pi --basis both
```

