# AlphaPWA JAX 单机多卡与多节点 Docker 部署指南

本目录提供用于在 GPU 集群上构建、同步、验证与运行 AlphaPWA 多节点 JAX 分布式拟合的工具脚本与配置模板。

## 文件说明

| 文件 | 用途 |
|---|---|
| [Dockerfile.jax](Dockerfile.jax) | 面向 **NVIDIA DGX Spark**（`aarch64`、GB10 / `sm_121`、CUDA 13.2）：从源码编译适配 `sm_121` 的 NCCL，安装 `jax[cuda13]` 并预置 RoCE/IB 环境变量。 |
| [Dockerfile.jax-rtx3090](Dockerfile.jax-rtx3090) | 面向 **NVIDIA RTX 3090 及常见 `x86_64` CUDA 12 GPU 服务器**（`sm_86`，驱动 `>= 525/535` / CUDA 12.2）：通过 `micromamba` 安装 `jax=0.10.2` + `jaxlib=*=cuda12*`，默认无 IB/RoCE 绑定，适用于单机多卡及纯以太网多节点。 |
| [node_config_example.toml](node_config_example.toml) | 多节点集群拓扑示例配置：定义 `[header]`、`[[worker]]` 与 `[container]`。 |
| [sync_image.sh](sync_image.sh) | 通过 `docker save \| ssh ... docker load` 将 header 上的容器镜像批量分发至所有 worker。 |
| [test_multinode.py](test_multinode.py) | 最小 JAX 分布式通信与 `pmap`/`NamedSharding` 数据分片自检脚本。 |
| [run_test_multinode.sh](run_test_multinode.sh) | 在配置的所有节点上启动容器执行 `test_multinode.py`。 |
| [run_fit_multinode.sh](run_fit_multinode.sh) | 将本地 `--workdir` 通过 `rsync` 同步至各节点，并发启动多节点容器执行拟合，结束后自动取回 `output/`。 |
| [stop_multinode.sh](stop_multinode.sh) | 停止所有节点上正在运行的拟合容器。 |

## 1. 构建容器镜像与单机运行

### 1.1 RTX 3090 / `x86_64` CUDA 12 服务器

```bash
docker build -f docker/Dockerfile.jax-rtx3090 -t alphapwa-jax:rtx3090 docker/
```

如需自定义基础 CUDA 镜像或通过 HTTP 代理拉取依赖，可在构建时显式传入 `--build-arg`：

```bash
docker build \
  --build-arg CUDA_IMAGE=nvidia/cuda:12.2.0-devel-ubuntu22.04 \
  --build-arg HTTP_PROXY=http://<proxy-host>:<port> \
  --build-arg HTTPS_PROXY=http://<proxy-host>:<port> \
  -f docker/Dockerfile.jax-rtx3090 -t alphapwa-jax:rtx3090 docker/
```

单机多卡直接挂载仓库根目录运行 `agent.likelihood.fit`：

```bash
docker run --rm --gpus all --network=host --shm-size=8g \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONPATH=/workspace \
  -v "$PWD:/workspace" -w /workspace \
  alphapwa-jax:rtx3090 \
  python3 -m agent.likelihood.fit analyses/fit_examples/cases/<case> --check-only
```

### 1.2 DGX Spark（`sm_121` / CUDA 13）

```bash
docker build -f docker/Dockerfile.jax -t jax:latest docker/
```

若需要通过 HTTP 代理拉取依赖，可在构建时显式传入：

```bash
docker build \
  --build-arg HTTP_PROXY=http://<proxy-host>:<port> \
  --build-arg HTTPS_PROXY=http://<proxy-host>:<port> \
  -f docker/Dockerfile.jax -t jax:latest docker/
```

## 2. 集群网络配置（RDMA/RoCE 与纯以太网）

多节点间需先配置好 **免密 SSH 登录** 与各节点之间的网络互通。复制 `node_config_example.toml` 按实际集群修改：

```toml
[header]
IP = "192.168.1.13"
PORT = 12345
Username = "nvidia"
IB_IF = "rocep1s0f1,roceP2p1s0f1"   # RDMA/RoCE HCA 列表；纯以太网请留空 ""

[[worker]]
IP = "192.168.1.12"
Username = "nvidia"
IB_IF = "rocep1s0f1,roceP2p1s0f1"

[container]
image = "jax:latest"
container = "alphapwa-fit"
script = "run/fit_script.py"
env = [
    "NCCL_DEBUG=VERSION",
    "NCCL_IGNORE_CPU_AFFINITY=1",
]
```

### RoCE / InfiniBand 模式
- 为 `[header]` 与每个 `[[worker]]` 设置正确的 `IB_IF`（脚本仅在非空时注入 `-e NCCL_IB_HCA=...`）。
- 可根据网卡拓扑按需添加 `NCCL_IB_GID_INDEX`、`NCCL_IB_TC`、`NCCL_NET_PLUGIN=none` 等环境变量。

### 纯以太网（TCP Socket）模式
- 若节点间无 RDMA 网卡（如 RTX 3090 通用服务器），请移除或留空 `IB_IF`（使 `NCCL_IB_HCA` 不被强制指定为 IB 设备）。
- 多节点启动容器时**务必**设置：`--shm-size=8g`（防止容器默认 64 MB `/dev/shm` 导致 NCCL 报错）、`-e XLA_FLAGS="--xla_gpu_enable_command_buffer="`（禁用 CUDA graph，避免跨节点 all-reduce 失败）、`-e NCCL_IB_DISABLE=1`、`-e NCCL_SOCKET_IFNAME=<eth_iface>` 与 `-e JAX_ENABLE_X64=1`。
- **先启动 chief（`JAX_PROCESS_ID=0`）**，待协调端口监听就绪后再启动各 worker。

`node_config` 中的 `[container]` 示例配置（若使用自定义镜像 `alphapwa-jax:rtx3090`）：

```toml
env = [
    "JAX_ENABLE_X64=1",
    "XLA_FLAGS=--xla_gpu_enable_command_buffer=",
    "NCCL_IB_DISABLE=1",
    "NCCL_SOCKET_IFNAME=eth0",   # 替换为实际通信网卡名，如 enp4s0
    "NCCL_DEBUG=WARN",
]
```

## 3. 分发镜像与连通性测试

```bash
# 1) 从 header 向所有 worker 分发镜像
./docker/sync_image.sh path/to/node_config.toml

# 2) 运行多节点 JAX + NCCL 通信测试
./docker/run_test_multinode.sh path/to/node_config.toml
```

## 4. 启动与管理多节点拟合

每个节点通过以下三个环境变量加入同一个 JAX Coordinator 集群：
- `JAX_COORDINATOR_ADDRESS=<header_ip>:<port>`
- `JAX_NUM_PROCESSES=<1 + num_workers>`
- `JAX_PROCESS_ID=<0 for header, 1..N for workers>`

容器均采用 `--rm --gpus all --privileged --network=host --shm-size=8g` 启动。

```bash
# 启动多节点拟合（必须显式指定 --workdir）
./docker/run_fit_multinode.sh \
    --workdir analyses/fit_examples/cases/psi_phif_4k \
    --config path/to/node_config.toml

# 紧急中止所有节点上的拟合容器
./docker/stop_multinode.sh path/to/node_config.toml
```

关于 AlphaPWA 内核如何采用 **Event-Sharded**（按事例分片、参数多播、`jax.hessian` 二阶信息与局部拟合加速）完成多卡 / 多节点并行似然求解，请参考 `skills/pwa-likelihood/references/fit-and-multigpu.md` 及 `agent/likelihood/fit.py`。
