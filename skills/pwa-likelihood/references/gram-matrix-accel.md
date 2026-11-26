# 质量宽度固定时的 $M$ 矩阵（Gram）+ Data 预融合加速

当模型中**全部共振态线形参数（质量、宽度、Flatté 耦合常数、位垒半径等）固定**时，总振幅对自由复耦合退化为严格线性组合。此时可以把百万量级 MC 事例的归一化积分离线/初始化期一次压缩为固定的 $M \times M$ 厄米半正定 Gram 矩阵（通常简称 **$M$ 矩阵**），并将 Data 侧振幅基底预融合成紧致 `complex128` 矩阵，从而在拟合迭代中彻底消除 $O(N_{\mathrm{MC}})$ 逐事例计算。

---

## 1. 适用条件与硬边界

### 唯一前提：全线形冻结

总振幅必须在全部事例与极化槽位上严格写成：

$$A(e, k; g) = \sum_{m=0}^{M-1} g_m \cdot \chi_m(e, k)$$

其中 $\chi_m(e, k)$ 完全不依赖任何优化参数，$g = (g_0, \dots, g_{M-1})^\top \in \mathbb{C}^M$ 为独立复耦合向量。

> ⚠️ **硬性禁区（静默错误，不会报错）**：只要有任何一个质量、宽度、Flatté 参数、位垒半径或其它非线性线形参数在拟合中**浮动**，就**绝对禁止**使用预先构造的固定 $M$ 矩阵！优化器会正常跑完并给出“看似收敛”的终点，但目标值与梯度在每一步都是错的（浮动线形必须回归逐事例 `dplex` 路径）。

### 罚项兼容性

* **高斯先验 `C_prior(args)`**：只依赖自由参数向量 `args`，与 $M$ 矩阵加速完全正交，直接保留原公式即可。
* **份额罚项 `C_frac`**：当线形全固定时同样兼容，但**必须分族维护多个独立矩阵**：
  * 相干分母 $D = \sum_{e,k} |\sum_R A_R|^2 \propto g^\dagger M_{\mathrm{total}} g$ 可直接复用总 Gram 矩阵；
  * 各族分子 $F_R = \sum_{e,k} |A_R|^2 = g_R^\dagger M_R g_R$ 只能按 `case` 的原本族划分分别为每个族 $R$ 构建对应的子 Gram 矩阵 $M_R$（若 `C_frac` 用 `truth` 样本算份额，则对 `truth` 样本构建）。切勿把多族合并到一个 $M_R$ 里（份额对分组敏感，合组会混入干涉交叉项）。

### 适用收益判断

* 最具收益场景：$N_{\mathrm{MC}}$ 很大（$10^5\text{–}10^7$）、独立复耦合数 $M$ 中等（$\sim 10\text{–}200$）、需要多起点（multi-start）反复收敛拟合的固定线形任务。
* 单步求解时，MC 归一化代价从 $O(N_{\mathrm{MC}} \cdot N_{\mathrm{ch}})$ 降为 $O(M^2)$，彻底与 $N_{\mathrm{MC}}$ 解耦；同时极小的计算图可把 XLA 编译与单步梯度耗时压低 1–2 个数量级。

---

## 2. 数学推导与共用耦合合并

### 2.1 从子通道到 $M$ 个独立复耦合列

设每个独立复耦合为 $g_m = x_m + i y_m$（$m = 0, \dots, M-1$；若存在固定锚点，构建基矩阵时依然保留全部 $M$ 列，拟合时在外层或输入切片固定锚点坐标，保持基正交完整且与锚点重选解耦）。

在确定横向极化槽位 $K$ 之后（非辐射道通常 $K=2$，且必须在构建前先切片：`cartesian` 取 `[0, 1]`，`helicity_cascade` 取 `[0, 2]`），第 $c$ 条子通道携带的纯运动学+固定线形系数为：

$$V_c(e, k) = \mathrm{scale}_c \cdot \Bigl(\prod_{j \in \mathrm{props}(c)} f_j(s_j(e))\Bigr) \cdot W_c(e, k)$$

其中 $\mathrm{scale}_c$ 直接取 `fit_start.<basis>.toml` 的 `[scale]`（与原版似然一致）。若子通道集合 $\mathcal{C}(m)$ 共享同一个独立耦合 $g_m$，则第 $m$ 列基振幅为其相干叠加：

$$\chi_{e, k, m} = \sum_{c \in \mathcal{C}(m)} V_c(e, k)$$

**共用耦合（`tie` / 共轭镜像衰变树）规则**：

* 每条跟随通道（例如电荷共轭左右树）必须**先乘各自的 `scale`、各自不变质量处的不变量线形 $R_l(s_l)$ / $R_r(s_r)$ 与各自的角张量 $W_c$**，再相干累加进领头耦合对应的同一列 `col`；
* 这样得到的基底维度是最小的 $M$（独立复耦合数）而非总道数 $N_{\mathrm{ch}}$：一方面避免 $M$ 矩阵尺寸无谓膨胀，另一方面消除共轭镜像树若拆成两列（当结构近似对称时可能引入的病态）之外的冗余度，使 $M$ 保持严格满秩正定。

### 2.2 将 $(e, k)$ 展平构造 $M$ 矩阵

把批内或全量 MC 事例的事例轴 $e \in \{0,\dots,N_{\mathrm{MC}}-1\}$ 与横向极化轴 $k \in \{0,\dots,K-1\}$ 合并展平，基矩阵记为复矩阵：

$$X = R + i I \in \mathbb{C}^{(K N_{\mathrm{MC}}) \times M}$$

其中 $R = \operatorname{Re}(X)$、$I = \operatorname{Im}(X)$ 为实矩阵。因为单事例强度是对物理横向极化**非相干求和**（$\sum_{k=0}^{K-1} |A(e,k)|^2$），全 MC 样本的平均强度为：

$$\langle I \rangle_{\mathrm{MC}}(g) = \frac{1}{N_{\mathrm{MC}}} \sum_{e=0}^{N_{\mathrm{MC}}-1} \sum_{k=0}^{K-1} \left|\sum_{m=0}^{M-1} X_{(e,k), m}\, g_m\right|^2 = \frac{1}{N_{\mathrm{MC}}} \|X g\|_2^2 = g^\dagger M g$$

将 $X^\dagger X = (R^\top - i I^\top)(R + i I)$ 展开，得到 $M \times M$ 厄米矩阵的实部与虚部形式：

$$M = \frac{1}{N_{\mathrm{MC}}} X^\dagger X = \underbrace{\frac{1}{N_{\mathrm{MC}}}(R^\top R + I^\top I)}_{\operatorname{Re}(M)\text{（实对称）}} + i \underbrace{\frac{1}{N_{\mathrm{MC}}}(R^\top I - I^\top R)}_{\operatorname{Im}(M)\text{（实反对称）}}$$

> ⚠️ **极化轴归一化常见错漏**：归一化分母是 **$N_{\mathrm{MC}}$**，**绝对不是** $K \cdot N_{\mathrm{MC}}$！因为 $\langle I \rangle_{\mathrm{MC}}$ 是「先对 $k$ 求和得到单事例强度，再对 $N_{\mathrm{MC}}$ 个事例求平均」。若多除了 $K$，NLL 会偏差常数 $N_{\mathrm{data}} \log K$。

### 2.3 带权（Weighted）MC 的推广

若真实样本中 MC 带有逐事例权重 $w_e$（含可能出现负权重的情况，如 sPlot / 背景扣除后蒙特卡洛）：

$$M = \frac{\sum_{e=0}^{N_{\mathrm{MC}}-1} w_e \sum_{k=0}^{K-1} \chi_{e,k}^\dagger \chi_{e,k}}{\sum_{e=0}^{N_{\mathrm{MC}}-1} w_e}$$

展平到极化维度后，对每个 `(e, k)` 行赋予权重 $w_{(e,k)} = w_e$，计算：
* 实部累加：`(w[:, None] * r).T @ r + (w[:, None] * i).T @ i`
* 虚部累加：`(w[:, None] * r).T @ i - (w[:, None] * i).T @ r`

切勿采用 `sqrt(w) * r` 技巧（当存在 $w_e < 0$ 时会出复数或 `NaN`）；采用行加权乘法则对任意实权重严格成立。同时注意负权重下 $M$ 未必半正定（若需做数值门禁检查，应相应调整 PSD 断言或单独核验权重符号）。

---

## 3. 工程实现模式（流式构建 $M$ + Data 预融合）

### 3.1 流式分块累加与内存释放

直接在 `load_data` 阶段按 `batch_size`（例如 `100_000`）分块把 MC 张量/标量送入计算设备构建 $M$：

1. 设备上峰值显存**只占单批 `batch_size` 大小**，可在单卡轻松消化数千万 MC 事例；
2. 每批只返回微小的 $(M, M)$ 实虚累加量到宿主（host）侧合并；
3. 循环结束后除以总样本权重（非加权即 `float(n_mc)`），**立即 `del` 全部 MC 原始数组**，不让海量 MC 常驻主存或 GPU 显存；
4. 显式计算非厄米舍入误差与对称化：
   * `raw_herm_err = max(max|G_re - G_re.T|, max|G_im + G_im.T|)`，门禁 `< 1e-13`；
   * 显式投影：`gram_re = 0.5 * (G_re + G_re.T)`，`gram_im = 0.5 * (G_im - G_im.T)`；
   * 打包为连续双精度复矩阵：`gram_c = np.ascontiguousarray(gram_re + 1j * gram_im)`；
   * 非负权重下检查 `np.linalg.eigvalsh(gram_c).min() >= -1e-14 * max_eig`。

### 3.2 Data 侧两种模式对比：`gram_mc` vs `gram_full_c128`

| 模式 | MC 侧表示 | Data 侧表示 | 适用说明 |
|---|---|---|---|
| **模式 A（`gram_mc`）** | `gram_re` / `gram_im` (`M, M`) | 保留逐族张量与逐事例线形（原版 Data 路径） | 适合做“纯 MC 替换”的消融验证；Data 计算仍含 `dplex` 与线形开销 |
| **模式 B（`gram_full_c128`，推荐）** | `gram_c` (`M, M`, `complex128`) | 预乘融合为单一连续数组 `data_chi_c` (`N_data, K, M`, `complex128`) | **极速主推**：Data 与 MC 均化为单个原生复数 GEMV/vdot，图极小、编译快、单步最快 |

**为什么推荐原生 `complex128` 而不是手工拆分实虚 `packed DGEMM`？**
* 两者在双精度下占用**完全相同的字节数**（一个 `complex128` = 2 个 `float64` = 16 B）；
* 手写拆分方案（如 `R @ [x, y]` 与 `I @ [x, y]`）需要维护多张数组与加减重组节点；原生 `complex128` 使 `data_chi_c.reshape(N_data * K, M) @ g` 在 XLA 中直接降维成单次高吞吐 cuBLAS `ZGEMV` 内核，计算图更紧凑，冷编译耗时与稳态单步耗时均显著更低。

### 3.3 自包含代码骨架（可直接改编进 `<case>/likelihood_gram.py`）

```python
import os
os.environ.setdefault("JAX_ENABLE_X64", "1")

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


def _pick_compute_device():
    """在 load_data 内构造 M 时选设备：优先 GPU，CPU 环境下安全回退。"""
    try:
        gpus = jax.devices("gpu")
        if gpus:
            return gpus[0]
    except RuntimeError:
        pass
    return jax.devices()[0]


@jax.jit
def _mc_chunk_gram(t_chunk, s_chunk, scales_dict):
    # _build_basis_chunk 对本批 B 条事例返回 (chi_re, chi_im)，形状均为 (B, K, M)，
    # 其中各子通道已各自乘好 scale、固定线形（tie 的左右树按各自 s_l/s_r 计算），
    # 再按独立耦合列 m 相干叠加。
    chi_re, chi_im = _build_basis_chunk(t_chunk, s_chunk, scales_dict)
    n2 = chi_re.shape[0] * chi_re.shape[1]          # K * B
    r = chi_re.reshape(n2, -1)                      # (K * B, M)
    i = chi_im.reshape(n2, -1)                      # (K * B, M)
    g_re = r.T @ r + i.T @ i
    g_im = r.T @ i - i.T @ r
    return g_re, g_im


def _build_mc_gram(raw_mc, s_mc, scales, n_mc, keep, batch_size=100_000):
    dev = _pick_compute_device()
    scales_j = {
        k: jax.device_put(np.asarray(v, dtype=np.float64), dev)
        for k, v in scales.items()
    }
    n_couplings = ...  # M: 独立复耦合数
    g_re_acc = np.zeros((n_couplings, n_couplings), dtype=np.float64)
    g_im_acc = np.zeros((n_couplings, n_couplings), dtype=np.float64)

    for i0 in range(0, n_mc, batch_size):
        i1 = min(i0 + batch_size, n_mc)
        t_chunk, s_chunk = _slice_chunk_to_device(raw_mc, s_mc, i0, i1, keep, dev)
        gr, gi = _mc_chunk_gram(t_chunk, s_chunk, scales_j)
        g_re_acc += np.asarray(jax.block_until_ready(gr), dtype=np.float64)
        g_im_acc += np.asarray(jax.block_until_ready(gi), dtype=np.float64)

    g_re_raw = g_re_acc / float(n_mc)               # 分母是 n_mc，不是 K * n_mc
    g_im_raw = g_im_acc / float(n_mc)
    raw_herm_err = float(max(
        np.max(np.abs(g_re_raw - g_re_raw.T)),
        np.max(np.abs(g_im_raw + g_im_raw.T)),
    ))
    assert raw_herm_err < 1e-13, f"MC Gram 原始非厄米误差过大: {raw_herm_err:.3e}"

    gram_re = 0.5 * (g_re_raw + g_re_raw.T)
    gram_im = 0.5 * (g_im_raw - g_im_raw.T)
    gram_c = np.ascontiguousarray(gram_re + 1j * gram_im, dtype=np.complex128)
    eigs = np.linalg.eigvalsh(gram_c)
    assert eigs.min() >= -1e-14 * max(float(eigs.max()), 1e-300), (
        f"非负权重下 Gram 出现显著负特征值: min={eigs.min():.3e}, max={eigs.max():.3e}"
    )
    return gram_c, raw_herm_err


def likelihood(args, data):
    """原生 complex128 快速路径（支持 jax.grad 与 jax.jvp(jax.grad(...)) 自动微分）。"""
    # 若某坐标包含固定锚点，先拼接/展开成完整的 M 维实虚参数再组合 g
    g = args[0::2] + 1j * args[1::2]                # (M,) complex128
    chi = data["data_chi_c"]                        # (N_data, K, M) complex128
    n_data, n_pol, n_m = chi.shape

    amp = chi.reshape(n_data * n_pol, n_m) @ g      # 单次 ZGEMV
    i_data = (amp.real * amp.real + amp.imag * amp.imag).reshape(n_data, n_pol).sum(axis=1)

    # 必须用 jnp.vdot（自动对第一参数 g 取共轭），严禁写成 jnp.dot！
    i_mc_mean = jnp.real(jnp.vdot(g, data["gram_c"] @ g))

    tiny = jnp.finfo(jnp.float64).tiny
    return (-jnp.sum(jnp.log(jnp.maximum(i_data, tiny)))
            + n_data * jnp.log(jnp.maximum(i_mc_mean, tiny)))
```

> **自动微分说明**：`jax.grad`（实参数输入 → 实标量输出，底层经全纯/Wirtinger 对偶规则精确传回实梯度）与 `jax.jvp(jax.grad(likelihood), ...)` 都可以直接穿过上述 `complex128` 矩阵运算自动求导，与 `dplex` 实虚手拆给出双精度浮点等价的梯度和 HVP（相对差通常在 $10^{-16}\text{–}10^{-15}$ 量级）。

---

## 4. 与 `agent/likelihood/fit.py` 及 `verify_impl.py` 的契约适配

### 4.1 `load_data` 的设备上下文与纯 NumPy 返回契约

* `agent/likelihood/fit.py` 强制校验 `load_data` 返回值全部为 `numpy.ndarray`，并且驱动会把 `load_data` 包在 `with jax.default_device(jax.devices("cpu")[0]):` 中调用；
* 若在 `load_data` 内部调用 GPU 做流式矩阵累加，务必像上文 `_pick_compute_device()` 那样**显式查询 GPU 并提供 CPU 安全回退**（否则在 `JAX_PLATFORMS=cpu` 的验证/测试环境下直接索引 GPU 会抛 `RuntimeError`）；
* 计算结束后把微小的 `gram_c`（`M × M`）与 `data_chi_c`（`N_data × K × M`）通过 `np.ascontiguousarray(np.asarray(...))` 转回纯 NumPy 数组返回，放卡与分片统一交回驱动。

### 4.2 键名与 `place_data` / `role_sizes` 自动分片规则

`agent/likelihood/fit.py` 根据字典键前缀决定数据放置策略：

* 以 `data_` / `mc_` / `truth_` 开头的键被视为**逐事例数组**，沿所有同前缀数组**共有的轴**分片到多卡；其余前缀的键一律作为**常量**复制到每张卡；
* **硬约定**：Gram 矩阵 $M$ 必须命名为 `gram_c`（或 `gram_re` / `gram_im`），**绝对不能以 `mc_` 开头**（比如 `mc_gram` 会导致 `role_sizes` 报没有共同事例轴，或把 `(43, 43)` 错误理解成 43 个事例）。
* **小样本 `N_data ≤ max(K, M)` 时 `role_sizes` 的潜在边界**：若 `data` 中只有一个键 `data_chi_c` 且形状为 `(n_data, K, M)`，`fit.py::role_sizes` 在单配列下会取 `max(shape)`。当极小冒烟测试取 `n_data <= M`（例如 `n_data = 20, M = 43`）时，`max(shape)` 会误把 `M` 当成事例数并破坏分片/长度判断。
  * **规避做法**：保证正常拟合 `n_data > M`，或在 `load_data` 中同步放入一维权/占位数组 `data_weight`（或 `data_ones`，形状 `(n_data,)`），使同前缀共享轴的交集永远唯一确定为 `{n_data}`。

### 4.3 与 `verify_impl.py` 的职责边界与两阶段验收门禁

`agent/likelihood/verify/verify_impl.py` 是面向标准逐事例契约写的（要求 `intensity(args, data, "mc_")` 返回长度为 `n_mc` 的逐事例强度向量，并核查 `role_sizes(data)["mc_"] == n_mc`）。因此推荐采用**两层分工**：

1. **标准基准文件**：每个 case 保留已通过 `verify_impl.py` 全部检查的逐事例版 `<case>/likelihood.py`；
2. **加速实现文件**：同目录下另写固定线形加速版 `<case>/likelihood_gram.py`，拟合时通过 `fit.py` 的 `--impl` 参数接入：
   ```bash
   $PY -m agent.likelihood.fit <case_dir> --impl <case_dir>/likelihood_gram.py --basis cartesian
   ```

在用加速版跑正式多起点拟合之前，**必须**以 `<case>/likelihood.py` 为现算参考跑通以下三项等价性门禁（不通过禁止放行）：

| 检查项 | 具体要求 | 判据 |
|---|---|---|
| **1. Gram 矩阵性质** | 检查未对称化前的 `raw_herm_err`、对称化后的厄米性及最小特征值（非负权重） | `raw_herm_err < 1e-13`；对称后 `max|M - M^H| < 1e-15`；`min_eig >= -1e-14 * max_eig` |
| **2. 多点全算子对拍** | 覆盖中等规模与全量 `n_mc`；测点含 `x0` + 至少 2 个**虚部与相位均非零**的随机点；分别比对 `L`、整条 `grad` 与随机方向 `HVP` | 三项相对误差全部 `< 1e-12`（常规可达到 $10^{-16}\text{–}10^{-15}$） |
| **3. 边界切分契约** | 验证 `n_data=0` / `n_mc=0` 表示全量、超上限截断；验证多卡/CPU 模拟分片结果与单卡一致 | 事例数严格一致；分片相对差 `< 1e-12` |

---

## 5. 常见陷阱排错表

| 症状 / 坑 | 根因 | 正确处理 |
|---|---|---|
| 优化正常收敛但物理终点完全不对 | 在质量、宽度或其它线形参数浮动时错用了固定 $M$ 矩阵 | 只要有任何线形参数浮动，立刻退回标准逐事例 `likelihood.py` |
| 纯实耦合点对拍通过，一加随机相位梯度/似然立刻错 | `i_mc_mean` 错用 `jnp.dot(g, M @ g)`（未对左端 $g$ 取共轭） | 改用 **`jnp.vdot(g, data["gram_c"] @ g)`** |
| `L` 整体差固定偏移 $N_{\mathrm{data}} \log K$，梯度刚好一致 | 构建 $M$ 时按展平行数 `K * n_mc` 作分母，而非按事例数 `n_mc` | 严格用 **`g_acc / float(n_mc)`**（极化分量是求和而非平均） |
| `x0` 处 `L` 对不上或 $M$ 出现近似零特征值 | `tie` 共轭镜像树没有先各自乘线形和 `scale` 再相加、或拆成重复列 | 每棵树先乘自己的 `scale`、`R_l/R_r` 与张量，再**累加到同一独立列 `col`** |
| `fit.py` 报错 `没有共同的事例轴长度` 或在 43 维切片 | 把 $M$ 矩阵命名为 `mc_gram`，触发 `place_data` 按事例轴分片 | 改名为不带 `mc_` 前缀的 `gram_c`（或 `gram_re` / `gram_im`） |
| `--check-only` 在 `JAX_PLATFORMS=cpu` 下报找不到 GPU | `load_data` 内部写死 `jax.devices("gpu")[0]` | 封装 `_pick_compute_device()`：有 GPU 用 GPU，无则安全回退 `jax.devices()[0]` |
| `n_data <= M` 的极小测试下分片/计数异常 | `data` dict 只有三维 `data_chi_c`，`role_sizes` 的 `max(shape)` 误挑中了列维度 `M` | 正常样本确保 `n_data > max(K, M)`，或额外传入一维 `data_weight` / `data_ones (n_data,)` |
