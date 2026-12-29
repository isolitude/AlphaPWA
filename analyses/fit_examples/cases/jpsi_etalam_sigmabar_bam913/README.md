# case `jpsi_etalam_sigmabar_bam913`

BESIII BAM-00913: J/psi -> eta Lambda Sigmabar0 (Lambda(1670), Lambda(1810))

> 本文件由 `python -m agent.likelihood.build.case build <case> --only readme` 生成。人手写的输入在 `case.toml`；实测事实在 `tensors/index.toml`。

## 共振族（相干求和）

| 族 | spec | 道数 | 复耦合 | m (GeV) | Γ (GeV) | 传播子 |
|---|---|---|---|---|---|---|
| `lam1670` | `jpsi_lam1670` | 2 | 2 | 1.669 | 0.0527 | BW |
| `lam1810` | `jpsi_lam1810` | 2 | 2 | 1.881 | 0.0824 | BW |

合计 **4 道 -> 4 个复耦合**（8 个实参，每道 `g = const + i·theta`）。

## 四动量（tf-pwa 相空间）

布局 `x,y,z,E`，键 `Lam, Sigmabar, Eta`。data / mc / truth 可以用**不同的文件**（各自的事例数与 seed），这里是实际用到的每一份。

| roles | 文件 | 事例数 | seed | 生成器 | 守恒(rel) | 在壳 max | 最紧阈值余量 |
|---|---|---|---|---|---|---|---|
| data,mc,truth | `data/momenta.npz` | 20000 | 913 | `tf_pwa.phasespace.generate_phsp` | 4.26e-16 | 6.66e-16 | 8.19e-05 |

余量为正是**必要条件**：`Qabc` 变负会让 `B1/B2` 的 `sqrt` 出 NaN。

## 张量 cache

| spec | source | roles | 表象 | 形状 | dtype | max abs | 生成 |
|---|---|---|---|---|---|---|---|
| `jpsi_lam1670` | `default` | data,mc,truth | `helicity_cascade` | `[2, 20000, 3, 2, 2]` | `complex128` | 0.123 | 3.92 s |
| `jpsi_lam1810` | `default` | data,mc,truth | `helicity_cascade` | `[2, 20000, 3, 2, 2]` | `complex128` | 0.0941 | 3.76 s |

本 case 只有 `helicity_cascade` 一份 cache（外自旋轴（`canonical_top_rest`）：Jpsi[-1.0, 0.0, 1.0] × Lam[-0.5, 0.5] × Sigmabar[-0.5, 0.5]；初态极化：`polarization = 'ee_transverse'`）。

## 参数表

`params/free_params.toml`：12 项，其中 0 项冻结。
初值是 `coupling_scale = 0.2`、`coupling_init = "balanced"` 下的**随机相位**，不是拟合结果。

`params/resonances_config.toml`：传播子配置（4 项：4 项自由、0 项冻结）。

## 重跑

```bash
# cwd = 仓库根（含 agent/ 的目录）
python -m agent.likelihood.build.case build analyses/fit_examples/cases/jpsi_etalam_sigmabar_bam913
python -m agent.likelihood.verify.verify_impl analyses/fit_examples/cases/jpsi_etalam_sigmabar_bam913/likelihood.py analyses/fit_examples/cases/jpsi_etalam_sigmabar_bam913 --basis helicity_cascade
```

