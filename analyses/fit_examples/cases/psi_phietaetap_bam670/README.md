# case `psi_phietaetap_bam670`

BESIII BAM-00670 (PRL 134, 191901 (2025)): ψ(3686) → φηη'

> 本文件由 `python -m agent.likelihood.build.case build <case> --only readme` 生成。人手写的输入在 `case.toml`；实测事实在 `tensors/index.toml`。

## 共振族（相干求和）

| 族 | spec | 道数 | 复耦合 | m (GeV) | Γ (GeV) | 传播子 |
|---|---|---|---|---|---|---|
| `phi_2170_etap` | `psi_phietaetap_v_etap` | 1 | 1 | 2.162 | 0.1 | BWR_tf_s2 |
| `x_2300_etap` | `psi_phietaetap_h1_etap` | 4 | 4 | 2.316 | 0.089 | BWR_tf_s2 |
| `phi_2170_eta` | `psi_phietaetap_v_eta` | 1 | 1 | 2.162 | 0.1 | BWR_tf_s2 |
| `h1_1900_eta` | `psi_phietaetap_h1_eta` | 4 | 4 | 1.911 | 0.149 | BW |
| `x_2300_eta` | `psi_phietaetap_h1_eta` | 4 | 4 | 2.316 | 0.089 | BWR_tf_s2 |
| `phsp` | `psi_phietaetap_phif0` | 2 | 2 | 0 | 0 | none |

合计 **16 道 -> 16 个复耦合**（32 个实参，每道 `g = const + i·theta`）。

## 四动量（tf-pwa 相空间）

布局 `x,y,z,E`，键 `Kp, Km, Eta, Etap`。data / mc / truth 可以用**不同的文件**（各自的事例数与 seed），这里是实际用到的每一份。

| roles | 文件 | 事例数 | seed | 生成器 | 守恒(rel) | 在壳 max | 最紧阈值余量 |
|---|---|---|---|---|---|---|---|
| data,mc,truth | `data/momenta.npz` | 20000 | 670 | `tf_pwa.phasespace.generate_phsp` | 5.23e-16 | 1.44e-15 | 1.13e-04 |

余量为正是**必要条件**：`Qabc` 变负会让 `B1/B2` 的 `sqrt` 出 NaN。

## 张量 cache

| spec | source | roles | 表象 | 形状 | dtype | max abs | 生成 |
|---|---|---|---|---|---|---|---|
| `psi_phietaetap_v_etap` | `default` | data,mc,truth | `cartesian` | `[1, 20000, 3]` | `float64` | 178 | 2.36 s |
| `psi_phietaetap_v_etap` | `default` | data,mc,truth | `helicity_cascade` | `[1, 20000, 3]` | `complex128` | 10.9 | 3.50 s |
| `psi_phietaetap_h1_etap` | `default` | data,mc,truth | `cartesian` | `[4, 20000, 3]` | `float64` | 204 | 3.21 s |
| `psi_phietaetap_h1_etap` | `default` | data,mc,truth | `helicity_cascade` | `[4, 20000, 3]` | `complex128` | 9.54 | 4.98 s |
| `psi_phietaetap_v_eta` | `default` | data,mc,truth | `cartesian` | `[1, 20000, 3]` | `float64` | 204 | 2.33 s |
| `psi_phietaetap_v_eta` | `default` | data,mc,truth | `helicity_cascade` | `[1, 20000, 3]` | `complex128` | 12.3 | 3.64 s |
| `psi_phietaetap_h1_eta` | `default` | data,mc,truth | `cartesian` | `[4, 20000, 3]` | `float64` | 209 | 3.24 s |
| `psi_phietaetap_h1_eta` | `default` | data,mc,truth | `helicity_cascade` | `[4, 20000, 3]` | `complex128` | 8.93 | 4.88 s |
| `psi_phietaetap_phif0` | `default` | data,mc,truth | `cartesian` | `[2, 20000, 3]` | `float64` | 30.7 | 2.33 s |
| `psi_phietaetap_phif0` | `default` | data,mc,truth | `helicity_cascade` | `[2, 20000, 3]` | `complex128` | 4.62 | 3.67 s |

槽位语义是**承重约定**：协变侧末轴 = `(x, y, z)`，级联侧末轴 = `(λ=+1, 0, -1)`。横向强度取 `(x,y)` 与 `(±1)`，两边由 `W = EPS_A · T` 联系。

### 跨表象标定

`c_i` 定义为 `W_i = c_i · C_i`（协变侧经 `EPS_A` 后与级联侧比较）。残差 ~1e-15 说明两份 cache 是**同一振幅**、只差逐道复常数；残差大说明形状不同（真问题）。

⚠️ 这一节是**cache 构建期**的事实记录，只给 `verify_math` 的张量层检查用。likelihood **不读 `index.toml`、不乘 `c_i`**：拿到 cache 只做逐道归一化（`math.md` §4.1）。

| 族 | max_rel | 结论 |
|---|---|---|
| `phi_2170_etap` | 1.09e-13 | 只差常数 |
| `x_2300_etap` | 1.45e-14 | 只差常数 |
| `phi_2170_eta` | 1.76e-13 | 只差常数 |
| `h1_1900_eta` | 2.40e-14 | 只差常数 |
| `x_2300_eta` | 2.40e-14 | 只差常数 |
| `phsp` | 9.09e-15 | 只差常数 |

## 参数表

`params/free_params.toml`：54 项，其中 12 项冻结。
初值是 `coupling_scale = 0.1`、`coupling_init = "balanced"` 下的**随机相位**，不是拟合结果。

`params/resonances_config.toml`：传播子配置（22 项：10 项自由、12 项冻结）。

## 重跑

```bash
# cwd = 仓库根（含 agent/ 的目录）
python -m agent.likelihood.build.case build analyses/fit_examples/cases/psi_phietaetap_bam670
python -m agent.likelihood.verify.verify_impl analyses/fit_examples/cases/psi_phietaetap_bam670/likelihood.py analyses/fit_examples/cases/psi_phietaetap_bam670 --basis both
```

