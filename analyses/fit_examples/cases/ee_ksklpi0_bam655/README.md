# case `ee_ksklpi0_bam655`

BESIII BAM-00655 (JHEP 01 (2024) 180): e+e- -> Ks Kl pi0 @ 2.396 GeV

> 本文件由 `python -m agent.likelihood.build.case build <case> --only readme` 生成。人手写的输入在 `case.toml`；实测事实在 `tensors/index.toml`。

## 共振族（相干求和）

| 族 | spec | 道数 | 复耦合 | m (GeV) | Γ (GeV) | 传播子 |
|---|---|---|---|---|---|---|
| `phi_1020` | `ee_ksklpi0_phi` | 1 | 1 | 1.019 | 0.0042 | BWR_tf |
| `phi_1680` | `ee_ksklpi0_phi` | 1 | 1 | 1.68 | 0.15 | BWR_tf |
| `kst_892` | `ee_ksklpi0_kstar` | 2 | 1 | 0.8955 | 0.0473 | BWR_tf |
| `k2_1430` | `ee_ksklpi0_k2star` | 2 | 1 | 1.432 | 0.109 | BWR_tf |
| `kst_1680` | `ee_ksklpi0_kstar` | 2 | 1 | 1.718 | 0.322 | BWR_tf |

合计 **8 道 -> 5 个复耦合**（10 个实参，每道 `g = const + i·theta`）。

`tie` 的跟随道乘领头道的 `g`（见 `case.toml`），不单独计耦合。

## 四动量（tf-pwa 相空间）

布局 `x,y,z,E`，键 `Ks, Kl, Pi0`。data / mc / truth 可以用**不同的文件**（各自的事例数与 seed），这里是实际用到的每一份。

| roles | 文件 | 事例数 | seed | 生成器 | 守恒(rel) | 在壳 max | 最紧阈值余量 |
|---|---|---|---|---|---|---|---|
| data,mc,truth | `data/momenta.npz` | 20000 | 655 | `tf_pwa.phasespace.generate_phsp` | 8.96e-16 | 2.39e-15 | 4.61e-04 |

余量为正是**必要条件**：`Qabc` 变负会让 `B1/B2` 的 `sqrt` 出 NaN。

## 张量 cache

| spec | source | roles | 表象 | 形状 | dtype | max abs | 生成 |
|---|---|---|---|---|---|---|---|
| `ee_ksklpi0_phi` | `default` | data,mc,truth | `cartesian` | `[1, 20000, 3]` | `float64` | 17.5 | - |
| `ee_ksklpi0_phi` | `default` | data,mc,truth | `helicity_cascade` | `[1, 20000, 3]` | `complex128` | 3.09 | - |
| `ee_ksklpi0_kstar` | `default` | data,mc,truth | `cartesian` | `[2, 20000, 3]` | `float64` | 17.5 | - |
| `ee_ksklpi0_kstar` | `default` | data,mc,truth | `helicity_cascade` | `[2, 20000, 3]` | `complex128` | 3.08 | - |
| `ee_ksklpi0_k2star` | `default` | data,mc,truth | `cartesian` | `[2, 20000, 3]` | `float64` | 207 | - |
| `ee_ksklpi0_k2star` | `default` | data,mc,truth | `helicity_cascade` | `[2, 20000, 3]` | `complex128` | 15.9 | - |

槽位语义是**承重约定**：协变侧末轴 = `(x, y, z)`，级联侧末轴 = `(λ=+1, 0, -1)`。横向强度取 `(x,y)` 与 `(±1)`，两边由 `W = EPS_A · T` 联系。

### 跨表象标定

`c_i` 定义为 `W_i = c_i · C_i`（协变侧经 `EPS_A` 后与级联侧比较）。残差 ~1e-15 说明两份 cache 是**同一振幅**、只差逐道复常数；残差大说明形状不同（真问题）。

⚠️ 这一节是**cache 构建期**的事实记录，只给 `verify_math` 的张量层检查用。likelihood **不读 `index.toml`、不乘 `c_i`**：拿到 cache 只做逐道归一化（`math.md` §4.1）。

| 族 | max_rel | 结论 |
|---|---|---|
| `phi_1020` | 1.51e-13 | 只差常数 |
| `phi_1680` | 1.51e-13 | 只差常数 |
| `kst_892` | 4.42e-14 | 只差常数 |
| `k2_1430` | 1.17e-14 | 只差常数 |
| `kst_1680` | 4.42e-14 | 只差常数 |

## 参数表

`params/free_params.toml`：20 项，其中 2 项冻结。
初值是 `coupling_scale = 0.1`、`coupling_init = "balanced"` 下的**随机相位**，不是拟合结果。

`params/resonances_config.toml`：传播子配置（10 项：8 项自由、2 项冻结）。

## 重跑

```bash
# cwd = 仓库根（含 agent/ 的目录）
python -m agent.likelihood.build.case build analyses/fit_examples/cases/ee_ksklpi0_bam655
python -m agent.likelihood.verify.verify_impl analyses/fit_examples/cases/ee_ksklpi0_bam655/likelihood.py analyses/fit_examples/cases/ee_ksklpi0_bam655 --basis both
```

