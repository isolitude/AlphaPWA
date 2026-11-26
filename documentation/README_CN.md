# AlphaPWA 中文文档总览

欢迎使用 **AlphaPWA** —— 面向粒子物理分波分析（Partial Wave Analysis, PWA）的统一张量形式化、JAX 高性能拟合与多 Agent 自动化分析框架。

---

## 核心特性

1. **统一衰变链 Spec 与多种张量表象（`agent/tensor/`）**
   - 从单一 TOML 衰变链规范描述粒子树与分波道（自动枚举或显式指定 `(l, s)`）。
   - 同时支持 **Covariant Cartesian**、**Helicity**（经 `EPS_A` 旋转）、**Helicity Cascade**（含 Chung $W^n$ 因子与辐射 / 一般自旋）及 **Omega** 表象，自动生成不依赖框架、支持 JAX XLA `jit` 的自足张量构建脚本。
   - 详见 [tensor_cache_generation.md](tensor_cache_generation.md) 与 [agent/tensor/HELICITY_SPIN.md](../agent/tensor/HELICITY_SPIN.md)。

2. **高可读性 per-case 似然生成与数值对拍（`agent/likelihood/`）**
   - 以确定性脚本（`agent/likelihood/build/` 与 `gen/build_materials.py`）先将 `case.toml`、`specs/*.toml` 与参数约束摊平，再通过 LLM Agent 生成显式展开、易于物理学审阅的 `likelihood.py`。
   - 内置 `agent/likelihood/verify/` 校验器，在机器精度容差（`1e-12`）下核对似然值、解析/自动微分梯度、单双卡分片等价性与份额罚项。

3. **单机多卡与多节点分布式 JAX 拟合（`agent/likelihood/fit.py` & `docker/`）**
   - 按事例维分片（Event-Sharded）、参数多播，天然扩展至多卡与多机分布式集群（支持 RoCE/InfiniBand 与纯以太网）。
   - 支持双精度（`jax_enable_x64`）与二阶优化及协方差误差估计。
   - 容器构建与集群启动工具见 [docker/README.md](../docker/README.md)。

4. **AI 技能与远程 GPU 插件（`skills/` & `plugins/`）**
   - [skills/pwa-likelihood/](../skills/pwa-likelihood/SKILL.md)：端到端分波分析工作流与加速最佳实践技能说明。
   - [plugins/agy-remote/](../plugins/agy-remote/plugin.json)：本地 IDE / CLI 与远程 GPU 集群之间的零轮询任务桥接与 SSH/SFTP MCP 插件（后续计划补充 `dsh-remote`）。

---

## 快速上手导航

- 📘 **中文快速入门教程**：[Tutorial_CN.md](Tutorial_CN.md)
- 📗 **English Tutorial**：[Tutorial_EN.md](Tutorial_EN.md)
- ⚙️ **张量缓存生成技术手册**：[tensor_cache_generation.md](tensor_cache_generation.md)
- 🧪 **衰变链张量示例**：[analyses/tensor_examples/README.md](../analyses/tensor_examples/README.md)
- 📊 **端到端拟合 Case 示例**：[analyses/fit_examples/README.md](../analyses/fit_examples/README.md)
- 🐳 **多节点 JAX Docker 部署**：[docker/README.md](../docker/README.md)
- 🛠️ **Skills 与 Plugins 安装指引**：[skills/README.md](../skills/README.md)、[plugins/README.md](../plugins/README.md)
