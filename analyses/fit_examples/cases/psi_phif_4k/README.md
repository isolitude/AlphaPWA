# case `psi_phif_4k`

ψ(2S)→φf_J→(K⁺K⁻)(K⁺K⁻)：7 族物理模型

> 本文件由 `python -m agent.likelihood.build.case build <case> --only readme` 生成。人手写的输入在 `case.toml`；实测事实在 `tensors/index.toml`。

## 共振族（相干求和）

| 族 | spec | 道数 | 复耦合 | m (GeV) | Γ (GeV) | 传播子 |
|---|---|---|---|---|---|---|
| `ex8_phif0_980` | `ex8_phif0_4k` | 2 | 2 | 0.9795 | 0 | flatte980 |
| `ex8_phif0_1710` | `ex8_phif0_4k` | 2 | 2 | 1.676 | 0.1627 | BW |
| `ex8_phif0_2470` | `ex8_phif0_4k` | 2 | 2 | 2.575 | 0.1576 | BW |
| `ex8_phif2_1270` | `ex8_phif2_4k` | 5 | 5 | 1.29 | 0.196 | flatte1270 |
| `ex8_phif2_1525` | `ex8_phif2_4k` | 5 | 5 | 1.522 | 0.08577 | BW |
| `ex8_phif2_2150` | `ex8_phif2_4k` | 5 | 5 | 2.162 | 0.1591 | BW |
| `ex8_phif2_2340` | `ex8_phif2_4k` | 5 | 5 | 2.548 | 0.324 | BW |

合计 **26 道 -> 26 个复耦合**（52 个实参，每道 `g = const + i·theta`）。

## 四动量（tf-pwa 相空间）

布局 `x,y,z,E`，键 `Kp, Km, Pip, Pim`。data / mc / truth 可以用**不同的文件**（各自的事例数与 seed），这里是实际用到的每一份。

| roles | 文件 | 事例数 | seed | 生成器 | 守恒(rel) | 在壳 max | 最紧阈值余量 |
|---|---|---|---|---|---|---|---|
| data,mc,truth | `data/momenta.npz` | 200000 | 0 | `synthetic phase-space + φf_J MC (phi fixed at 1.019)` | 4.82e-16 | - | - |

余量为正是**必要条件**：`Qabc` 变负会让 `B1/B2` 的 `sqrt` 出 NaN。

## 张量 cache

| spec | source | roles | 表象 | 形状 | dtype | max abs | 生成 |
|---|---|---|---|---|---|---|---|
| `ex8_phif0_4k` | `default` | data,mc,truth | `cartesian` | `[2, 200000, 3]` | `float64` | 25.6 | 0.95 s |
| `ex8_phif0_4k` | `default` | data,mc,truth | `helicity_cascade` | `[2, 200000, 3]` | `complex128` | 3.81 | 2.42 s |
| `ex8_phif2_4k` | `default` | data,mc,truth | `cartesian` | `[5, 200000, 3]` | `float64` | 1.68e+04 | 106.17 s |
| `ex8_phif2_4k` | `default` | data,mc,truth | `helicity_cascade` | `[5, 200000, 3]` | `complex128` | 331 | 4.31 s |

槽位语义是**承重约定**：协变侧末轴 = `(x, y, z)`，级联侧末轴 = `(λ=+1, 0, -1)`。横向强度取 `(x,y)` 与 `(±1)`，两边由 `W = EPS_A · T` 联系。

### 跨表象标定

`c_i` 定义为 `W_i = c_i · C_i`（协变侧经 `EPS_A` 后与级联侧比较）。残差 ~1e-15 说明两份 cache 是**同一振幅**、只差逐道复常数；残差大说明形状不同（真问题）。

⚠️ 这一节是**cache 构建期**的事实记录，只给 `verify_math` 的张量层检查用。likelihood **不读 `index.toml`、不乘 `c_i`**：拿到 cache 只做逐道归一化（`math.md` §4.1）。

| 族 | max_rel | 结论 |
|---|---|---|
| `ex8_phif0_980` | 9.14e-15 | 只差常数 |
| `ex8_phif0_1710` | 9.14e-15 | 只差常数 |
| `ex8_phif0_2470` | 9.14e-15 | 只差常数 |
| `ex8_phif2_1270` | 9.19e-15 | 只差常数 |
| `ex8_phif2_1525` | 9.19e-15 | 只差常数 |
| `ex8_phif2_2150` | 9.19e-15 | 只差常数 |
| `ex8_phif2_2340` | 9.19e-15 | 只差常数 |

## 参数表

`params/free_params.toml`：81 项，其中 14 项冻结。
初值是 `coupling_scale = 0.1` 下的**随机相位**，不是拟合结果。

`params/resonances_config.toml`：只写传播子（质量/宽度先冻结）。

## 重跑

```bash
# cwd = 仓库根（含 agent/ 的目录）
python -m agent.likelihood.build.case build analyses/fit_examples/cases/psi_phif_4k
python -m agent.likelihood.verify.verify_impl analyses/fit_examples/cases/psi_phif_4k/likelihood.py analyses/fit_examples/cases/psi_phif_4k --basis both
```

