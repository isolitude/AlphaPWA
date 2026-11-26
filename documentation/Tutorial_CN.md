# AlphaPWA 快速入门教程（中文版）

本教程介绍如何在本地或 GPU 服务器上安装 **AlphaPWA**，校验并生成张量缓存，生成/验证单衰变道 `likelihood.py`，以及运行单机或分布式 JAX 最大似然拟合。

---

## 1. 环境安装与准备

AlphaPWA 需要 Python `>= 3.11`。建议使用虚拟环境或已配置 CUDA JAX 的容器环境（见 [../docker/README.md](../docker/README.md)）。

```bash
git clone https://github.com/isolitude/AlphaPWA.git
cd AlphaPWA

# 以可编辑模式安装核心包（含 agent 包与控制台入口）
pip install -e .

# 或直接使用仓库源码并附加基础依赖
pip install -r requirements.txt
export PYTHONPATH="$PWD"
```

> 若需使用大语言模型驱动的流水线（`python -m agent.cli`），请在 `.env` 文件或环境变量中设置 OpenAI 兼容接口密钥（如 `EASYTRANS_API_KEY`）。确定性的张量生成、构建、对拍与拟合命令**无需任何 API Key 即可离线运行**。

### 配置 Skills 与 Plugins（可选）

- **Skills**：将 `skills/pwa-likelihood` 链接或复制到您的智能体工作区技能目录（例如 `.agents/skills/`），详见 [../skills/README.md](../skills/README.md)。
- **Plugins**：若需通过 MCP 桥接远程 SSH/SFTP GPU 计算节点，请参考 [../plugins/README.md](../plugins/README.md) 编译并启用 `plugins/agy-remote`。

---

## 2. 步入一：校验衰变链与生成张量脚本

`analyses/tensor_examples/specs/` 包含了覆盖 3 体、4 体、6 体与辐射衰变的典型物理衰变链 `*.toml` 规范。以 `ex5_kst2.toml` 或内置的 `agent/tensor/specs/phif2.toml` 为例：

```bash
# 查看衰变树与分波道枚举
python -m agent.tensor show analyses/tensor_examples/specs/ex5_kst2.toml

# 严格校验拓扑、量子数、道表与 [[basis]] 配置
python -m agent.tensor check analyses/tensor_examples/specs/ex5_kst2.toml

# 发射自足的张量构建脚本到指定目录（不依赖 agent.tensor 运行时）
python -m agent.tensor emit analyses/tensor_examples/specs/phif2.toml --out-dir /tmp/gen_phif2

# 列出已注册表象与手写协变道库
python -m agent.tensor bases
python -m agent.tensor chains
```

详细原理、多表象转换与后端切换（`TENSOR_BACKEND=jax|numpy|auto`）请参阅 [tensor_cache_generation.md](tensor_cache_generation.md)。

---

## 3. 步骤二：构建拟合 Case 数据与张量缓存

`analyses/fit_examples/` 提供 6 个典型物理案例（`psi_pipipi0`、`psi_kkpi0`、`psi_kkpipi`、`psi_omega_kk`、`psi_phi4pi`、`psi_phif_4k`）。仓库默认仅保留轻量级配置与参考结果，不包含大体积四动量与张量缓存 `.npz` 文件。

可使用 `agent.likelihood.build.case` 在本地生成相空间四动量、构建张量缓存、初始化自由参数表与起始向量：

```bash
# 查看子命令选项
python -m agent.likelihood.build.case --help

# 对指定 case 构建所需阶段（以 psi_phif_4k 为例）
python -m agent.likelihood.build.case build analyses/fit_examples/cases/psi_phif_4k
```

如需分步重新构建某个环节，可使用 `--only {specs,momenta,tensors,params,start,calibrate,readme}` 与 `--force`。

---

## 4. 步骤三：使用 Agent 生成（或核对）per-case `likelihood.py`

每个拟合 case 的 `likelihood.py` 均直接将物理共振族、传播子线形与耦合展开写定。您可以使用内置智能体流水线自动从物理规则生成该文件，或直接检视已有参考实现：

```bash
# 1) 根据 case.toml 与 spec 确定性渲染各 case 简报与完整 Prompt
python -m agent.likelihood.gen.build_materials \
    --cases-root analyses/fit_examples/cases \
    --out-dir analyses/fit_examples/gen_llm/fragments

# 2) 检查 Agent 流水线静态配置是否完整
python -m agent.cli \
    --workdir analyses/fit_examples \
    --config gen_llm/llm_config_likelihood.toml \
    --check-only

# 3) 运行生成（需有效 API Key；可用 --stage 指定单个 case）
python -m agent.cli \
    --workdir analyses/fit_examples \
    --config gen_llm/llm_config_likelihood.toml
```

---

## 5. 步骤四：数值与梯度精度验证

在执行任何长时间拟合前，应使用内建验证器对实现的 `likelihood.py` 运行逐项测试（对比基准 NLL、`jax.grad` 整条梯度、固定参数屏蔽与两设备分片一致性）：

```bash
# 校验传播子公式与复数辅助库
python -m agent.likelihood.verify.verify_propagators
python -m agent.likelihood.verify.verify_dplex

# 验证具体 case 的 likelihood.py
python -m agent.likelihood.verify.verify_impl \
    analyses/fit_examples/cases/psi_phif_4k/likelihood.py \
    analyses/fit_examples/cases/psi_phif_4k \
    --basis cartesian
```

---

## 6. 步骤五：运行 JAX 拟合与多节点加速

确认四动量与张量缓存已构建就绪后，即可通过共享驱动执行拟合（单机多卡自动分片，或配合 `--check-only` 先做连通性预检）：

```bash
# 本地运行检查（单步求值与分片对拍）
python -m agent.likelihood.fit \
    analyses/fit_examples/cases/psi_phif_4k \
    --basis cartesian \
    --check-only

# 执行正式最大似然拟合
python -m agent.likelihood.fit \
    analyses/fit_examples/cases/psi_phif_4k \
    --basis cartesian \
    --n-data 20000 \
    --n-mc 100000
```

如需在多台 GPU 节点上以容器方式部署并启用分布式 JAX（RoCE / InfiniBand 或纯以太网），请继续阅读 [../docker/README.md](../docker/README.md)。
