# case `psi_omega_kk`

ψ(2S)→ωK⁺K⁻：ω(三体节点) + f₀/f₂ 七道

> 本文件由 `python -m agent.likelihood.build.case build <case> --only readme` 生成。人手写的输入在 `case.toml`；实测事实在 `tensors/index.toml`。

## 共振族（相干求和）

| 族 | spec | 道数 | 复耦合 | m (GeV) | Γ (GeV) | 传播子 |
|---|---|---|---|---|---|---|
| `ex4_omega` | `ex4_omega_kk` | 7 | 7 | 0.782 | 0.0085 | BW |

合计 **7 道 -> 7 个复耦合**（14 个实参，每道 `g = const + i·theta`）。

## 四动量（tf-pwa 相空间）

布局 `x,y,z,E`，键 `Kp, Km, Pi0, Pip, Pim`。data / mc / truth 可以用**不同的文件**（各自的事例数与 seed），这里是实际用到的每一份。

| roles | 文件 | 事例数 | seed | 生成器 | 守恒(rel) | 在壳 max | 最紧阈值余量 |
|---|---|---|---|---|---|---|---|
| data,mc,truth | `data/momenta.npz` | 20000 | 3 | `tf_pwa.phasespace.generate_phsp` | 2.10e-15 | 6.66e-15 | 2.92e-04 |

余量为正是**必要条件**：`Qabc` 变负会让 `B1/B2` 的 `sqrt` 出 NaN。

## 张量 cache

| spec | source | roles | 表象 | 形状 | dtype | max abs | 生成 |
|---|---|---|---|---|---|---|---|
| `ex4_omega_kk` | `default` | data,mc,truth | `cartesian` | `[7, 20000, 3]` | `float64` | 3.82e+04 | 11.99 s |

本 case 只有 `cartesian` 一份 cache（spec 未声明另一个 `[[basis]]`），因此没有跨表象比较。

## 参数表

`params/free_params.toml`：16 项，其中 0 项冻结。
初值是 `coupling_scale = 0.1` 下的**随机相位**，不是拟合结果。

`params/resonances_config.toml`：只写传播子（质量/宽度先冻结）。

## 似然测试结果

设备 `cpu:0`，jax 0.11.1（x64=True）。

| 表象 | 值+梯度 (s) | 事例/秒 |
|---|---|---|
| `cartesian` | 3.05e-03 | 1.31e+07 |

| 表象 | grad vs FD | HVP vs FD |
|---|---|---|
| `cartesian` | 2.0e-08 | 8.3e-08 |

## 重跑

```bash
# cwd = 仓库根（含 agent/ 的目录）
python -m agent.likelihood.build.case build analyses/fit_examples/cases/psi_omega_kk
python -m agent.likelihood.verify.verify_impl analyses/fit_examples/cases/psi_omega_kk/likelihood.py analyses/fit_examples/cases/psi_omega_kk --basis cartesian
```

