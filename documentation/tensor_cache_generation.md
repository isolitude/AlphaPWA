# 框架级 Tensor 缓存代码生成（`agent/tensor/`）

本文说明 `agent/tensor/` 的设计、Spec 规范、多表象发射与数值后端机制。它是跨分析复用的框架核心组件：**从一份衰变链 TOML 规范，同时生成协变张量与螺度等多种表象的自足缓存构建脚本**。

---

## 1. 目录结构

```text
agent/tensor/
  spec.py            统一 TOML schema：粒子树、道表、[[basis]] 校验与解析
  basis.py           表象注册表（cartesian / cov_to_helicity / helicity / omega）
  crosscheck.py      cartesian 与 omega 表象之间的逐事例跨算法对比工具
  chains/            逐道手写协变表达层（按链名组织，生成时按需内联）
    phif0/           psi(2S) -> phi f0（2 条道）
    phif2/           psi(2S) -> phi f2（5 条道）
    rhopi/           rho' -> phi pi（修正版与历史参考形式）
    b1pi/            b1 -> phi pi（S/D 波共 8 条道）
    kstpi/           K*0 / K*2 -> phi pi（含 CORRECTION.md 说明）
    rhopi5/          rho5 -> pi+ pi- pi0 三体置换族（J=5, l=5）
    ex1_pipipi0_rho/ rho(1^-) -> pi+ pi- pi0 三体置换族
    ex1_pipipi0_rho3/
    ex2_kkpi0_rho/
    ex2_kkpi0_kstar{,3,5}/
    ex4_omega_kk/    omega -> 3pi 三体节点例
    ex6_phi4pi_{ss,rr,f2s}/   phi + 4pi 六体末态各分支
    radiative/       辐射衰变 E1 等道
    rhof2/           通用自旋 (1)+(2) 链
    b_jpsi_lambda_pbar/
  kernels/
    _backend.py      数值后端开关：jax 优先，无 jax 时回退 numpy（TENSOR_BACKEND）
    omega.py         与 tf-pwa 无关的螺旋度级联运行时（CG / Wigner-D / Chung Eq.52）
    covariant.py     Chung 协变张量核心（T_l / B_l / P^(J) / omega_mu 等）
    helicity.py      EPS_A 旋转：由笛卡尔协变张量映射至螺旋度基
  emitter.py         按 [[basis]] 生成自足、jax 优先的张量脚本
  cli.py             python -m agent.tensor {show|check|emit|run|verify|bases|chains}
  specs/             内建通用示例 spec（如 phif0.toml, phif2.toml）
  tests/             物理测试预留目录
```

---

## 2. 一份 TOML，多种表象

以 $\psi(2S)\to\phi f_2\to(K^+K^-)(\pi^+\pi^-)$ 为例：

```toml
[chain]
name   = "phif2"
top    = "psi2s"
l_max  = 4
suffix = ""            # 对应默认 Omega.npy / K.npy / M.npy / g.npy

[input]
keys   = ["Kp", "Km", "Pip", "Pim"]
layout = "x,y,z,E"

[particles.psi2s]
J = 1; mass = 3.686; parity = -1; daughters = ["phi", "f2"]
# ... 其余中间态与末态粒子定义

# 省略 [[channel]] 时，系统依据宇称守恒与角动量三角形法则自动枚举 (l, s)

[[basis]]
name   = "cartesian"
kernel = "covariant"
env    = { TENSOR_BASIS = "cartesian", HELICITY_LAYER = "0" }

[[basis]]
name   = "helicity"
kernel = "helicity"
env    = { TENSOR_BASIS = "helicity", HELICITY_LAYER = "1" }
```

`f_0`（仅 $s=1, l=0,2$ 两条道）与 `f_2`（5 条道）通常拆分成独立 TOML。两者的张量末轴（$\phi$ 极化指标）长度一致，`f0` 的自旋投影为 1 维标量，可在拟合端共用同一缩并约定。

---

## 3. `chains/` 存储与内联规则

协变张量的每条道保存在 `agent/tensor/chains/<chain_name>/<channel>.py` 中并导出同名函数；`emitter` 生成缓存脚本时会把使用到的道函数内联进目标脚本，从而保证**生成脚本在运行时不依赖 `agent.tensor` 包即可独立执行**。

- **动态解析参数**：不同末态拓扑（如 4 体 $\phi f_J$ 与 3 体置换族 `u_rho_12(psi, Pip1, Pim2, Pi0)`）参数签名不同，`emitter` 与 `covariant.compute_event` 均按参数名解析四动量映射。
- **跨目录复用与全局唯一名**：`emitter` 先查找 `[chain].chain_name` 对应目录，找不到时跨 `chains/` 全局查找；因此全局道名应当唯一。
- **多形态共存**：`emitter` 按 `[[channel]].name` 匹配文件名（例如修正版 `u_PP_1` 与历史形式参考 `u_PP_1_paper`），无需修改框架代码即可通过 TOML 切换。

---

## 4. 四种表象与 `EPS_A` 约定

| 表象名 (`basis`) | 缓存类型 | 拟合时旋转 | 强度公式 | 末轴分量 |
|---|---|---|---|---|
| `cartesian` | 笛卡尔张量 | 否 | $\|T_x\|^2+\|T_y\|^2$ | 3 |
| `cov_to_helicity` | 笛卡尔张量（共用文件） | **是** | $\sum_{\lambda=\pm 1}\|W_\lambda\|^2$ | 3 |
| `helicity` | 螺旋度张量（`EPS_A` 旋转） | 否 | $\sum_{\lambda=\pm 1}\|W_\lambda\|^2$ | 3 |
| `helicity_cascade` | 级联螺旋度（无手写协变约束） | 否 | $\sum_{\lambda=\pm 1}\|W_\lambda\|^2$ | 3 |
| `omega` | 级联张量因子（`Omega/K/M/g`） | 否 | $\sum_{\lambda=\pm 1}\|W_\lambda\|^2$ | 3 |

从笛卡尔振幅变换到螺旋度基底所使用的投影矩阵 `EPS_A` 属于承重物理约定：

```python
EPS_A = [[ 1/sqrt(2), -1j/sqrt(2), 0],   # lambda = +1
         [ 0,          0,          1],   # lambda =  0
         [-1/sqrt(2), -1j/sqrt(2), 0]]   # lambda = -1
```

该矩阵将空间三维矢量的笛卡尔分量映射到 $e^+e^-\to\psi(2S)$ 横向极化投影，确保 $|W_{+1}|^2 + |W_{-1}|^2 = |T_x|^2 + |T_y|^2$ 在机器精度下严格成立。

---

## 5. CLI 常用命令

```bash
# 查看衰变链树结构、道表及自动枚举的 (l, s)
python -m agent.tensor show  agent/tensor/specs/phif2.toml

# 严格校验拓扑、量子数、道表与 [[basis]] 约束
python -m agent.tensor check agent/tensor/specs/phif2.toml

# 列出已注册表象与可用手写道
python -m agent.tensor bases
python -m agent.tensor chains

# 生成自足的张量缓存构建脚本
python -m agent.tensor emit  agent/tensor/specs/phif2.toml --out-dir generated

# 一键发射并运行张量构建与交叉检验
python -m agent.tensor run   agent/tensor/specs/phif2.toml --momenta mom.npz --out out --n 20000

# 仅对已有不同表象输出运行跨算法一致性检查
python -m agent.tensor verify agent/tensor/specs/phif2.toml \
    --cartesian <cartesian_dir> --omega <omega_dir>
```

---

## 6. 数值后端与精度控制（JAX / NumPy）

`agent/tensor/kernels/_backend.py` 提供统一后端切换：

```bash
TENSOR_BACKEND=auto    # 默认：有 jax 时使用 jax，否则自动回退 numpy
TENSOR_BACKEND=jax     # 强制使用 jax（未安装时立即报错）
TENSOR_BACKEND=numpy   # 强制使用 numpy（无 GPU 环境或确定性对拍基准）
```

关键工程约束：
1. **必须启用双精度**：JAX 计算四维协变张量缩并时必须开启 `jax.config.update("jax_enable_x64", True)`，否则 `float32` 截断误差无法达到 `1e-12` 量级的缓存精度要求。
2. **分批运行 (`--batch`)**：高阶张量（例如 $P^{(4)}$ 8 阶张量）单事例内存开销较大，批量计算务必设置 `--batch 128` 等适当批大小以配合 XLA `jit` 编译与显存控制。
3. **四动量分量约定**：协变内核输入/输出约定为 `(x, y, z, E)`，而内部 `omega.py` 运行时采用 `(E, x, y, z)`；生成的脚本已自动处理对齐。
4. **`psi(2S)` 静态质量一致**：协变张量使用 `[chain].psi_mass` 近似静止 $\psi(2S)$ 四动量 `(0, 0, 0, psi_mass)`，而级联 `omega` 使用末态四动量之和；进行机器精度对拍时需确保 `[chain].psi_mass` 与样本中心质心能量一致。

---

## 7. 规则校验与物理建模注意事项

- **道表完整性校验 (`check_channels`)**：默认开启。启用时会将显式 `[[channel]]` 与宇称+角动量三角形自动枚举的全部 `(l, s)` 集合比对，防止遗漏或错标量子数。当仅建模全部道的子集、或 `(l, s)` 不是完备标签（例如 depth=3 且中间态存在多种衰变分支，如 `b1pi`、`kst2` 或三体 `omega`）时，需显式设置 `check_channels = false`。
- **深度与架构按表象分级**：
  - `omega` 表象要求所有非顶层共振仅有一组 `(l, s)`、不支持深度 `> 2` 树、且要求每条道共享同一棵衰变树（三体置换族如 `ex1_rho` 等会因共享单份 `Omega` 而出错）。
  - 置换多树族（`[[channel]].tree` 覆盖基础树）、深度 `>= 3` 级联树以及含中间态 Wigner D 因子（`wn = true`）的衰变链，应选用 `helicity_cascade` 或经手写道验证过的 `cartesian` / `helicity`。
- **三体节点的二元占位树**：当前 Spec 解析树强制每个非末态粒子仅有两个子粒子；对于真三体衰变对象（如 `ex4_omega_kk` 中的 $\omega \to \pi^+\pi^-\pi^0$），可在 `spec` 中写成二元占位树并设置 `check_channels = false`，同时由手写协变道函数调用 `kernels/covariant.py::omega_mu` 完成精确三体轴矢量计算。
