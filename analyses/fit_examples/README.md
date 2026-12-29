# AlphaPWA Likelihood Fit Examples

本目录提供 9 个端到端单衰变道分波分析拟合示例（case），覆盖不同的衰变拓扑、传播子线形、电荷共轭 / 置换结构、半整数自旋开外自旋以及多设备 JAX 并行评估与拟合。

## 包含的 9 个物理 Case

| Case | 过程 | 共振 / 线形特点 | 末态四动量键 |
|---|---|---|---|
| `psi_pipipi0` | $\psi(2S) \to \rho\pi^0 + \rho_3\pi^0 + \rho_5\pi^0$ | 三体置换对称（同拓扑多道） | `Pip, Pim, Pi0` |
| `psi_kkpi0` | $\psi(2S) \to (K^*K + \bar{K}^*K) + \rho\pi^0$ | 共振互换共轭树 + 同源混合 | `Kp, Km, Pi0` |
| `psi_kkpipi` | $\psi(2S) \to b_1\pi + \rho'\pi + K^*_0\pi + K^*_2\pi$ | 四粒子深度级联、`BW` 线形 | `Kp, Km, Pip, Pim` |
| `psi_omega_kk` | $\psi(2S) \to \omega f_2 \to (\pi^+\pi^-\pi^0)(K^+K^-)$ | $\omega$ 三体节点 + 占位张量树 | `Kp, Km, Pi0, Pip, Pim` |
| `psi_phi4pi` | $\psi(2S) \to \phi f_J \to (K^+K^-)(4\pi)$ | 六粒子子分支（$\sigma\sigma, \rho\rho, f_2\sigma$） | `Kp, Km, Pip, Pim, Pip2, Pim2` |
| `psi_phif_4k` | $\psi(2S) \to \phi f_J \to (K^+K^-)(K^+K^-)$ | 7 族耦合模型、`flatte980` / `flatte1270` / 双传播子与罚项 | `Kp, Km, Pip, Pim` |
| `ee_ksklpi0_bam655` | $e^+e^- \to \phi\pi^0 + \phi'\pi^0 + (K^*/K_2^*/K^{*\prime})\bar{K}^0$ | BESIII BAM-00655、`BWR_tf` 跑动宽度 + $C$ 宇称带符号 `tie` | `Ks, Kl, Pi0` |
| `psi_phietaetap_bam670` | $\psi(3686) \to \phi(2170)\eta^{(')} + X(2300)\eta^{(')} + h_1(1900)\eta + \phi f_0(\mathrm{NR})$ | BESIII BAM-00670（PRL 2025）、深度 3 级联（$1^{--}$ 含 $W^n$、$1^{+-}$ 四波 `SS/SD/DS/DD`）、`BWR_tf_s2` + 阈下 `BW` + 固定 $\phi(1020)$ 辅助传播子 | `Kp, Km, Eta, Etap` |
| `jpsi_etalam_sigmabar_bam913` | $J/\psi \to \Lambda(1670)\bar{\Sigma}^0 + \Lambda(1810)\bar{\Sigma}^0 \to \eta\Lambda\bar{\Sigma}^0$ | BESIII BAM-00913（PRD 2026）、半整数自旋开外自旋（`jacob_wick` 单基，$K=8$，$e^+e^-$ 横向极化）、浮动质量宽度 `BW` | `Lam, Sigmabar, Eta` |

> 说明：为保持仓库精简，各 case 仅随仓库附带元数据与参考结构（`case.toml`、`specs/*.toml`、`params/*.toml`、`data/*.meta.json`、`baselines/*.json`、`tensors/index.toml`、`tensors/report.json`、`likelihood.py`、`notes/`）。运行拟合前需先准备或生成四动量数据 `data/momenta.npz` 并构建张量缓存 `tensors/*.npz`。

## 标准工作流（仓库根目录）

1. **校验 Spec 并构建张量缓存**：参见 [tensor_examples/README.md](../tensor_examples/README.md) 与 `python -m agent.likelihood.build.case build analyses/fit_examples/cases/<case>`。
2. **（可选）重新渲染 Prompt 并用 Agent 生成 `likelihood.py`**：参见 [gen_llm/README.md](gen_llm/README.md)。
3. **验证 per-case `likelihood.py` 数值与梯度精度**：

```bash
PYTHONPATH=. python -m agent.likelihood.verify.verify_impl \
    analyses/fit_examples/cases/<case>/likelihood.py \
    analyses/fit_examples/cases/<case>
```

4. **执行 JAX 最大似然拟合**（详见 `agent/likelihood/fit.py` 与文档教程）：

```bash
PYTHONPATH=. python -m agent.likelihood.fit \
    analyses/fit_examples/cases/<case>
```
