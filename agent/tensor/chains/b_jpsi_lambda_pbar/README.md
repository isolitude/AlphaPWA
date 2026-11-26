# B⁻ → J/ψ Λ p̄：论文公式标准手写道（`chains/b_jpsi_lambda_pbar`）

本目录按生成器标准约定 `agent/tensor/chains/<chain>/<channel>.py`（一道一文件、函数名与道名一致）实现 PRL **131**, 031901 (arXiv:2210.10346) 补充材料 A 式 (1)–(3)、(8)–(10) 的全部 9 条 nominal LS 波，并包含 Ref. [2]（Mikhasenko 等，PRD **101**, 034033）的三处符号修正。

公共原语（`Geometry`、`small_d`、`ls_helicity`、`barrier`、`finish`、`kstar_wave`、`pn_wave`、`pcs_wave`）位于 `agent/tensor/kernels/paper_helicity.py`，使用 `_backend.xp` 编写，支持 NumPy / JAX 双后端及 `jit`。生成脚本通过 `agent/tensor/emitter.py` 的 AST 按需导入机制只拷贝并导入本链实际用到的内核模块与符号，不会把 `covariant.py` 的 $J/\psi$ 协变原语带入产物。

## 通道列表与输出轴

| 拓扑 | 道文件（一道一文件） | 单道输出形状 |
|---|---|---|
| NR(Λ p̄), $J^P=1^-$ | `NR_Lpbar_B_L{0,1,2}S{0,1,2}_R_L{0,2}S1.py`（6 条） | `(N, 2, 2, 2)` |
| NR(J/ψ p̄), $J^P=1/2^-$ | `NR_psipbar_B_L0S0_R_L1S_half.py`、`NR_psipbar_B_L0S0_R_L1S_3half.py`（2 条） | `(N, 2, 2, 2)` |
| Pcs, $J^P=1/2^-$ | `Pcs_B_L0S0_R_L0S_half.py`（1 条） | `(N, 2, 2, 2)` |

落盘缓存形状为 `(n_wave, N, 2, 2, 2)` `complex128`，轴序固定为 `["wave", "event", "pbar", "p", "delta_mu"]`（后三轴分别为 `(-1/2,+1/2)`、`(-1/2,+1/2)`、`(-1,+1)`），并伴随同名 `.npy.json` 元数据文件。

## 通过生成器统一编译与运行

三份 `ex10` spec 同时声明 `helicity_cascade`（与 `tf-pwa` 逐分量完全一致）与 `open_spin`（`kernel = "covariant"`，调用本目录论文手写道）：

```bash
for tag in nr_lambdapbar nr_jpsipbar pcs; do
  python -m agent.tensor check "analyses/tensor_examples/specs/ex10_b_jpsi_lambda_pbar_${tag}.toml"
  python -m agent.tensor emit  "analyses/tensor_examples/specs/ex10_b_jpsi_lambda_pbar_${tag}.toml" \
    --out-dir "/tmp/b_jpsi_generated/${tag}"
  TENSOR_BACKEND=numpy python "/tmp/b_jpsi_generated/${tag}/gen_tensor_b_jpsi_lambda_pbar_${tag}_covariant.py" \
    --momenta /absolute/path/events.npz --out /tmp/b_jpsi_cache --batch 4096
done
```

## 与 `tf-pwa` / `helicity_cascade` 的等价性

除去已知解析常数约定（$\sqrt{(2j+1)/(4\pi)}$、$H_{+1/2}=\sqrt{(1+\alpha)/2}$ vs $1$、标称 $q_0$、以及论文 Jacob–Wick $R_y(\pi)+(-1)^{j_c-\lambda_c}$ 相对 `tf-pwa` $R_x(\pi)$ 约定的拓扑常相位 `(1, 1, i)`），全部 9 条波 81 对复外线自旋内积相对 L2 差在 $10^{-15}$ 量级。
