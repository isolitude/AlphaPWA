# Jacob–Wick 级联与外线自旋

`helicity_cascade` 的 `formalism = "jacob_wick"` 模式生成整数及半整数自旋级联振幅，保留外线自旋，并将不同衰变链转换到同一个 canonical spin 基，供后续似然相干组合。省略 `formalism` 时仍使用原有 Chung 模式和原有缓存格式。本页是新模式的配置与输出参考。

与旧模式的整数自旋对拍显示：统一势垒半径、归一化及 Chung 因子后，b₁、ρ′、自旋 2 三个已有 spec 的 18 条波在 3072 个事件上直接逐元素一致，最大相对误差约 `2.1e-15`。同时开启／关闭因子使用生产 `add_covariant_term` 接口；验证范围为最终外线全为标量的过程。

进一步的**非辐射全量比较**覆盖 19 份适用 spec、106 条道及独立生成缓存：第二子粒子参考系与 `tf-pwa` 对齐（采用 $R_z(\phi-\pi)R_y(\pi-\theta)=R_z(\phi)R_y(\theta)R_x(\pi)$ 且顶点不乘 $(-1)^{J_c-\lambda_c}$）后，包含例 6 $\rho\rho$ 分支 14 条道在内的全部 106 条道均直接与旧 Chung 内核逐元素一致（无需反号）。

## 配置与生成

[三链示例](../../analyses/tensor_examples/specs/ex9_b_jpsi_lambda_pbar.toml) 包含 $B^-\to J/\psi\Lambda\bar p$ 的 $\Lambda\bar p$、$J/\psi\bar p$、$J/\psi\Lambda$ 三种配对，以及 $J/\psi\to\mu^+\mu^-$、$\Lambda\to p\pi^-$。它为每种配对选择一条示范分波，用于验证角分布和自旋干涉；它不是论文的完整 nominal model，未加入共振线形或效率模型。

ex10 按衰变链拆成独立配置：[NR(Λ p̄)](../../analyses/tensor_examples/specs/ex10_b_jpsi_lambda_pbar_nr_lambdapbar.toml)、[NR(J/ψ p̄)](../../analyses/tensor_examples/specs/ex10_b_jpsi_lambda_pbar_nr_jpsipbar.toml)、[Pcs](../../analyses/tensor_examples/specs/ex10_b_jpsi_lambda_pbar_pcs.toml)，分别展开 3×2、1×2、1×1 个 LS 组合，输出 `(6,N,1,2,2,2,2)`、`(2,N,1,2,2,2,2)`、`(1,N,1,2,2,2,2)` 三个缓存文件。固定半径 d=3 的势垒因子保留在缓存中，不含线形或自由系数组合。波表、独立外线自旋轴的定义、生成命令及九波 tf-pwa 复振幅对拍见 [NOMINAL_LS_CACHE.md](../../analyses/tensor_examples/tfpwa/NOMINAL_LS_CACHE.md)。

在原有 `helicity_cascade` basis 上选择新模式：

```toml
[[basis]]
name = "helicity_cascade"
kernel = "helicity_cascade"
formalism = "jacob_wick"
add_covariant_term = false
```

`add_covariant_term` 是 `[[basis]]` 级布尔设置，默认 `false`。对整数自旋、全部采用 LS 顶点的过程，设为 `true` 后对该 basis 的所有道、所有衰变顶点统一加入 Chung 因子：

$$
f^{J_b}_{|\lambda_b|}(\gamma_b)\,
f^{J_c}_{|\lambda_c|}(\gamma_c)\,W^{n_{LS}},
\qquad n_{LS}=(J_b+J_c+L-J_a)\bmod 2.
$$

W 是该顶点母粒子的事件质量，Wⁿ 在每个 LS 项内相乘，再组合 LS 项。该设置同时控制 f 和 Wⁿ，不需要另设 `wn=true`；Jacob–Wick 模式继续拒绝 `wn=true`，避免两个开关含义重叠。统一势垒约定后，其顶点附加因子对应旧内核的 `covariant=True, wn=True`；整链仍需核对自旋基与相位，ρρ 分支有上述固定负号。旧模式默认 `wn=False`，只含 f。

Chung f 的现有实现与 tf-pwa 一样仅支持整数自旋，固定螺旋度分析器也没有唯一的 L 来定义 Wⁿ。因此开启时会校验整个粒子表：含半整数自旋或固定螺旋度顶点则报错，不会静默跳过。本页 B→J/ψΛp̄ 的 ex9、ex10 应保持 `false`。开关不改变势垒半径、归一化或外线自旋轴；即使单独关闭势垒，开启的 f 和 Wⁿ 仍然生效。

在仓库根目录生成自足脚本：

```bash
python -m agent.tensor check analyses/tensor_examples/specs/ex9_b_jpsi_lambda_pbar.toml
python -m agent.tensor emit analyses/tensor_examples/specs/ex9_b_jpsi_lambda_pbar.toml --out-dir /tmp/llmpwa-spin-generated
```

生成的 `gen_tensor_b_jpsi_lambda_pbar_helicity_cascade.py` 接受原有 `--momenta`、`--out`、`--start`、`--n`、`--batch` 参数。输入 NPZ 必须包含 `mup`、`mum`、`p`、`pim`、`pbar`；示例声明四动量顺序为 `(E,x,y,z)`，单位 GeV。脚本及其同目录运行时副本可以脱离仓库运行。数值后端沿用 `TENSOR_BACKEND`，本扩展的物理测试已在 NumPy 后端验证。

## 顶点和量子数

| 字段 | 含义 |
|---|---|
| 粒子 `J`、分波 `s` | 非负整数或半整数，例如 `0.5`、`1.5`；非半整数在读入时报错 |
| 分波 `l` | 非负整数；角动量三角条件始终适用 |
| 粒子 `parity_conserved` | 默认 `true`；弱衰变顶点设为 `false`，此时枚举不使用宇称筛选 |
| 粒子 `barrier_radius` | 默认 `3.0`，单位 $\mathrm{GeV}^{-1}$，逐顶点控制位垒形状 |
| 粒子 `barrier_q0` | 可选正数，单位 GeV，为该顶点指定固定参考 breakup 动量 |
| 粒子 `barrier` | 默认 `true`；设为 `false` 时去掉轨道势垒，不改变独立的 Chung 因子开关 |
| 粒子 `helicity_couplings` | 固定螺旋度耦合表；每项为 `lambda_b`、`lambda_c`、`value=[实部,虚部]` |
| 粒子 `decay_model="hyperon"` | 固定 $1/2\to1/2+0$ 衰变分析器，使用 `alpha` 和以弧度表示的 `phi` |

`parity_conserved` 属于母粒子的衰变顶点。固定螺旋度耦合由用户按所需物理约束提供，生成器校验螺旋度范围、差值和重复条目；它不会再对该顶点自动枚举 $LS$。所有带自旋的粒子和需要静止系的中间态都必须是有质量粒子。光子继续使用已有辐射级联路线。

固定 hyperon 分析器采用与 `tf-pwa` 一致的归一化约定（$H_{+1/2}=1$）：

$$
H_{+1/2}=1,\qquad
H_{-1/2}=\sqrt{\frac{1-\alpha}{1+\alpha}}e^{-i\phi}.
$$

示例中 $\Lambda\to p\pi^-$ 取 $\alpha=+0.758$、$\phi=-6.5^\circ$；这与补充材料对 $\bar\Lambda$ 给出的参数通过 CP 关系对应。$J/\psi$ 顶点（`daughters = ["mum", "mup"]`）只给出两条相反螺旋度的 μ 子耦合，从而实现忽略 $\Delta_\mu=0$ 的近似。电荷共轭样本需要另外提供相应粒子、耦合和角度约定。

每条生成的缓存波在每个非固定顶点只能选择一个 $(l,s)$，避免把不同自由分波预先按单位系数相加。多组分波应明确展开为多条 `[[channel]]`；内核 API 的 `g_map` 可以直接按顶点提供复数 $LS$ 系数。若拟合要求生产与衰变耦合的因子化，组合波系数需要由拟合端构造为对应顶点耦合的乘积。

未显式指定 `barrier_q0` 时，每个 $LS$ 顶点自动按粒子标称质量 $(m_0,m_1,m_2)$ 计算参考动量 $q_0$，默认采用 `barrier_factor_norm = true` 的归一化形式 $(q/q_0)^l\sqrt{P_l(q_0^2d^2)/P_l(q^2d^2)}$（与 `tf-pwa` `barrier_factor_norm: true` 及论文式 (9) 一致；若设 `barrier_factor_norm = false` 则为 $q^l\sqrt{P_l(q_0^2d^2)/P_l(q^2d^2)}$，设 `barrier_no_q0 = true` 则退回未归一的 $q^l/\sqrt{P_l(q^2d^2)}$）。新模式默认不乘 Chung 因子；`add_covariant_term=true` 同时加入 f 和 Wⁿ。自由共振质量引起的参考动量变化需要留在拟合阶段处理。

## 自旋基、相位与输出

每个顶点使用与 `tf-pwa` 一致的 SU(2) 约定：第一子粒子使用 $R_z(\phi)R_y(\theta)$，第二子粒子使用 $R_z(\phi-\pi)R_y(\pi-\theta)=R_z(\phi)R_y(\theta)R_x(\pi)$，顶点不附加 $(-1)^{j_c-\lambda_c}$ 相位。CG 系数采用补充材料式 (8) 的约定。完整的 SL(2,C) boost 链保留到外线静止系，再与从顶层静止系直接构造的 rotation-free boost 比较，得到外线 Wigner 旋转。过程保留半整数自旋的双覆盖符号，不通过 SO(3) 欧拉角重新选择符号。

内核输出轴为 `(N, 母粒子自旋, 有自旋末态1, ...)`。末态按 `[input].keys` 排序，自旋投影按 $-J,-J+1,\ldots,J$ 排序；每个轴均在共同的顶层静止系 canonical spin 基中。顶层自旋轴即使 $J=0$ 也保留。只有中间态指标在振幅内求和，外线指标留到强度阶段求和。

生成脚本直接保留内核的自旋轴，输出 `<chain>_spin.npy`，形状 `(n_wave,N,n_mother,*final_spins)`，并在生成目录及缓存输出目录写入同名 `.npy.json`。JSON 记录波顺序、粒子名、自旋投影、各轴长度、完整 `cache_axes`、`add_covariant_term` 和默认初态密度，并标记 `flattened: false`。上述五体示例输出 `(3,N,1,2,2,2,2)`，后五轴分别对应 `B,mup,mum,p,pbar`。μ 子也保留为完整 canonical spin 指标，因此没有直接采用论文的 Δμ 指标；固定顶点仍仅保留 Δμ=±1，没有增加物理自由度。

缓存生成只收缩内线指标。生成脚本不提供强度计算接口；逐波线形、复数系数组合、外线自旋求和及初态密度处理留给似然侧。

直接调用内核时：

```python
from agent.tensor.kernels import helicity_cascade as HC

amplitude = HC.chain_amplitude(
    momenta, chain, ls_map,
    formalism="jacob_wick",
    g_map=node_couplings,
    add_covariant_term=False,  # 整数自旋 LS 链可设为 True，同时加入 f 和 W^n
)
```

内核另保留 `HS.intensity` 作为物理验证工具；它接受原始自旋张量、历史展平数据及 `component_shape`，或 trace-one 的母粒子 `density` 矩阵，缓存生成不会调用它。不同链必须对齐到相同外线基后才可以相加；`align=False` 仅用于检查局部螺旋度分量。

## 与拟合端的接口范围

`agent/likelihood`（`spin.py`、`reference.py`、`build/case.py`、`build/resonances.py`、`gen/make_brief.py`、`verify/*`、`fit.py`）已支持读取 `<chain>_spin.npy` 及其 `.npy.json` sidecar 元数据，并可在 `case.toml` 的 `[case]` 段配置初态极化：

- `polarization = "ee_transverse"`（顶层 $1^{--}$ 默认）：对母粒子自旋轴 `axis=2` 取 `[0, 2]`（$m = \pm 1$），对应正负电子对撞束流 $z$ 轴横向极化；
- `polarization = "unpolarized"`（其余 $J_{\text{top}}$ 如 $0^-$、$1/2^+$ 默认）：保留全部母粒子自旋槽位；
- `mother_spins = [...]`：显式指定保留的母粒子自旋投影子集（与 `polarization` 二选一）。

`normalize_scale` 仍在投影前原始张量上计算；投影后的母粒子槽位与全部末态开自旋轴在 `load_data` 中展平为单一末尾指标 `K`（`(n_ch, N, K)`），后续相干求和、非相干模方和、解析梯度与多卡分片无需改动。单基 `jacob_wick` 案例在 `verify_impl` 中自动跳过无缓存的 `cartesian` 基（判据为 `38/38`）。`agent/likelihood/verify/verify_open_spin.py` 端到端覆盖 $0^-$（$D^0\to K_S^0\pi^+\pi^-$）、$1/2^+$（$\Lambda_c^+\to p K^-\pi^+$）和 $1^{--}$ 横向极化重子末态（$\psi(3686)\to p\bar p\pi^0$）三种拓扑并与原生 `tf-pwa@dev` 对拍。

共同 canonical spin 基与论文式 (1) 的共同螺旋度基是不同表象。本实现已验证 SU(2) 双覆盖、两费米子单态、阈值三链重耦合、极化 $\Lambda$ 的解析角分布，以及三链干涉在整体旋转和 boost 下的不变性；尚未与作者的完整振幅代码做逐事例对拍，因此示例不能视为论文拟合结果的复现。

与本地 tf-pwa 的三条示例波（`ex9`）及九条 nominal LS 波（`ex10`）均已完成逐事例直接对拍：无需任何归一化或相位转换因子（`factor ≡ 1`），复振幅、完整复干涉矩阵及总强度在约 $10^{-14}$–$10^{-13}$ 精度直接相等；详见 [NOMINAL_LS_CACHE.md](../../analyses/tensor_examples/tfpwa/NOMINAL_LS_CACHE.md)。

已完成一般自旋螺旋度与 Chung 开关、九波 $B \to J/\psi \Lambda \bar{p}$ `nominal_ls` 与 tf-pwa 参考、以及级联模式的跨表象与机器精度对拍验证；物理回归测试将在 [agent/tensor/tests/README.md](tests/README.md) 下重新组织。
