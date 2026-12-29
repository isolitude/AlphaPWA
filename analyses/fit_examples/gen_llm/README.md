# Per-case Likelihood 自动生成流水线

本目录保存 `analyses/fit_examples` 的批处理生成配置：

- [llm_config_likelihood.toml](llm_config_likelihood.toml)：9 个物理 case（`psi_pipipi0`、`psi_kkpi0`、`psi_kkpipi`、`psi_omega_kk`、`psi_phi4pi`、`psi_phif_4k`、`ee_ksklpi0_bam655`、`psi_phietaetap_bam670`、`jpsi_etalam_sigmabar_bam913`）的 agent stage 定义与 Prompt 校验 stage。
- `fragments/`：由确定性脚本渲染生成的各 case 简报与完整 Prompt（`prompt_<case>.md`）。

## 运行流程（在仓库根目录执行）

1. 生成 / 刷新所有 case 的 Prompt 材料：

```bash
PYTHONPATH=. python -m agent.likelihood.gen.build_materials \
    --cases-root analyses/fit_examples/cases \
    --out-dir analyses/fit_examples/gen_llm/fragments
```

2. 校验 Prompt 与磁盘配置一致：

```bash
PYTHONPATH=. python -m agent.likelihood.gen.build_materials \
    --check \
    --cases-root analyses/fit_examples/cases \
    --out-dir analyses/fit_examples/gen_llm/fragments
```

3. 启动生成流水线（需配置好 `.env` 或环境变量中的 LLM API Key）：

```bash
PYTHONPATH=. python -m agent.cli \
    --workdir analyses/fit_examples \
    --config gen_llm/llm_config_likelihood.toml
```

每个 agent stage 会读取对应 `fragments/prompt_<case>.md`，生成 `cases/<case>/likelihood.py`，并调用 `python -m agent.likelihood.verify.verify_impl` 完成与基准似然及梯度的数值对拍（相对容差 `< 1e-12`）。
