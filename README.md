# NMFlib

NMFlib 用纯 MoonBit 将非负矩阵分解为可解释的成分，能从文档中提取主题，并推断新文档的主题激活。

```text
Topic 0: planet, sun, solar
Topic 1: programming, language, general-purpose

Input: sixth planet solar system ring system mainly composed ice particles
New document 0: 6 known tokens, 4 OOV tokens (ignored)
New document 0 -> Topic 0
```

[安装使用](#安装使用) · [复现 Demo](#复现-demo) · [看数值验证](#数值验证与测试)

以上摘自 `examples/topic_modeling` 的实际输出。模型从 12 条 Wikidata 英文描述中提取了 3 个主题，这里展示其中两个。土星的描述未参与建词表或训练，推理时激活最高的是行星主题。

[Mooncakes](https://mooncakes.io/docs/L1r0gn/NMFlib) · [更新记录](CHANGELOG.md) · [Apache-2.0](LICENSE) · [CI](https://github.com/L1r0gn/NMFlib/actions/workflows/ci.yml)

## 安装使用

在调用方的模块根目录运行以下命令（需 Mooncakes 已收录 `0.1.3`）：

```bash
moon add L1r0gn/NMFlib@0.1.3
```

在调用方的 `moon.pkg` 中导入库包。若已有 `import` 块，只需加入带 `@nmf` 的那一行。

```moonbit
import {
  "L1r0gn/NMFlib/src" @nmf,
}
```

现在可用 `@nmf.Matrix::new` 构造矩阵，见[快速开始](#快速开始)。

## 复现 Demo

在本仓库根目录运行：

```bash
moon run examples/topic_modeling
```

程序先运行 [Wikidata 短文本示例](examples/topic_modeling/wikidata.mbt)（CC0，seed 5），再运行合成语料示例（seed 42）。两份语料都随包提供，无需联网。程序会检查留出文档与训练文本没有重复，并确认 `transform` 没有修改训练得到的 H。

[查看语料来源、参数和完整解读](examples/topic_modeling/README.md)

## 核心功能

**求解算法**
- MU：乘法更新算法。
- CD：循环坐标下降算法。

**损失函数**
- Frobenius 范数。
- Generalized KL Divergence（广义 KL 散度）。

**初始化方法**
- Random：基于 SplitMix64，固定 seed 可复现。
- NNDSVD：基于截断 SVD 的非负双奇异值初始化。
- NNDSVDa：使用输入矩阵均值填充 NNDSVD 结果中的精确零元素。

**正则化与评价指标**
- L1、L2 及组合正则化，作用于 W 和 H。
- Hoyer Sparsity：衡量非负向量的稀疏程度。

**模型 API**
- `fit` / `fit_transform`：模型训练。
- `transform`：固定训练得到的 H，对每个新样本独立求解 W。收敛判断仅计入 W 的正则项，批次顺序不影响结果。
- `inverse_transform`：根据 W、H 重构矩阵。
- `reconstruction_error`：计算 Frobenius 重构误差。
- `loss_value`：获取包含正则化项的完整优化目标。
- `sparsity`：计算 Hoyer 稀疏度。

提供矩阵校验、统一错误处理、收敛判断、模型状态保护和随机种子可复现能力。

## 环境要求

- MoonBit 工具链：`moonc >= 1.0.0-rc1`。已验证版本 `moon 0.1.20261126` / `moonc v1.0.0-rc1`。
- 无额外运行时依赖；仅数值参考验证脚本需要 Python 3.10 与 scikit-learn 1.7.2。

## 项目结构

```text
src/                         库实现与测试（同一包内）
  matrix.mbt                 矩阵类型、构造与校验
  loss.mbt                   Frobenius / 广义 KL 目标函数
  solver_mu.mbt              乘法更新求解器
  solver_cd.mbt              循环坐标下降求解器
  init.mbt svd_internal.mbt random.mbt    Random / NNDSVD / NNDSVDa 初始化
  nmf.mbt                    模型 API：fit / transform / inverse_transform 等
  metrics.mbt                Hoyer 稀疏度
  *_test.mbt                 自动化测试（含数值 fixture、属性测试、fuzz）
examples/quickstart/         最小可运行示例
examples/topic_modeling/     主题建模应用示例
validation/sklearn_reference/  scikit-learn 独立数值参考验证（可选工具）
scripts/                     CI 工具链安装、fixture 生成
```

## 快速开始

以下示例展示矩阵构造、模型配置和训练：

```moonbit
fn main {
  let v = @nmf.Matrix::new(
    3,
    3,
    [1.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0, 5.0, 6.0],
  ).unwrap()

  let config = @nmf.NMFConfig::new(n_components=2, seed=42UL)
  let model = @nmf.NMF::new(config)
  model.fit(v).unwrap()

  let w = model.w().unwrap()
  let h = model.h().unwrap()

  println("W: \{w.rows()}x\{w.cols()}, H: \{h.rows()}x\{h.cols()}")
  println("iterations=\{model.n_iter().unwrap()}, converged=\{model.converged().unwrap()}")
  println("reconstruction error = \{model.reconstruction_error(v).unwrap()}")
}
```

运行：

```bash
moon run examples/quickstart
```

实际输出：

```text
W: 3x2, H: 2x3
iterations=64, converged=true
reconstruction error = 1.8065620213588325
```

以上为精简版；`examples/quickstart/main.mbt` 提供同一流程的完整示例，逐项处理 `Result` 错误而不使用 `unwrap()`。

## 模型配置

所有参数均为标签参数，只有 `n_components` 必填。

```moonbit
let config = @nmf.NMFConfig::new(
  n_components=3,
  solver=@nmf.Solver::MU,
  loss=@nmf.Loss::KLDivergence,
  init=@nmf.Init::Random,
  max_iter=500,
  tol=1.0e-4,
  seed=42UL,
  l1_reg=0.001,
  l2_reg=0.0,
)
```

正则化目标：

$$
\Omega(W,H)=
\lambda_1(\lVert W\rVert_1+\lVert H\rVert_1)
+\frac{\lambda_2}{2}
(\lVert W\rVert_F^2+\lVert H\rVert_F^2)
$$

`loss_value()` 返回包含正则项的完整优化目标；`reconstruction_error()` 始终返回不含正则项的 Frobenius 重构误差。

默认正则化参数均为 `0.0`。负数、NaN 和 Infinity 会被拒绝。

模型训练后，可以通过 `model.w()`、`model.h()`、`model.n_iter()` 和 `model.converged()` 获取结果。未训练的模型调用结果读取接口会返回 `NotFitted`。

## Hoyer 稀疏度

```moonbit
let result = @nmf.sparsity([1.0, 1.0, 0.0, 0.0])
```

计算公式：

$$
S(x)=
\frac{\sqrt{n}-\frac{\lVert x\rVert_1}{\lVert x\rVert_2}}
{\sqrt{n}-1}
$$

取值范围为 `[0, 1]`，数值越大表示向量越稀疏。该接口接受单个非负向量，不直接计算矩阵级平均稀疏度。

对于样本 × 特征矩阵 V ≈ W · H：

- H 的每一行是一个成分在各特征上的权重。对它计算稀疏度，可以看一个主题的权重是否集中在少数词上。
- W 的每一行是一个样本在各成分上的激活。对它计算稀疏度，可以看一篇文档是否主要由少数主题构成。

## 数值验证与测试

[scikit-learn 对照分析](validation/sklearn_reference/results/analysis.md)和[逐组结果](validation/sklearn_reference/results/summary.csv)记录了 MU/Frobenius、MU/KL 和 CD/Frobenius 的历史实验。[实验说明](validation/sklearn_reference/README.md)给出了配置和复现步骤。

回归用例覆盖[混合量级计算与逐样本推理](src/numerical_regression_test.mbt)、[矩阵复制与乘法溢出](src/matrix_test.mbt)及[固定数值样例](src/fixtures_test.mbt)。

当前测试体系包括：

- 226 项自动化测试；
- wasm、wasm-gc、native、js 四个后端；
- 21 个固定数值参考 Fixtures；
- Python Reference Smoke；
- Quickstart 与 Topic Modeling 自动运行检查。

运行检查、构建与测试：

```bash
moon fmt --check
moon check --deny-warn

moon build
moon build --target wasm-gc
moon build --target js
moon build --target native

moon test --target wasm
moon test --target wasm-gc
moon test --target native
moon test --target js
```

GitHub Actions 自动执行代码检查（`fmt --check`、`check --deny-warn`）、四个后端的构建与测试、Python 参考验证，并运行两个应用示例。

## 当前限制

- CD 求解器目前仅支持 Frobenius 损失。
- KL 模式下，若初始因子导致正输入位置出现零重构值，可能返回 `NumericalError`。
- KL 推理时，若训练得到的 `H` 某列全为零，而新样本在该列取正值，`transform` 会返回 `NumericalError`。词表外词的处理建议见 [`NMF::transform` 的 API 注释](src/nmf.mbt)。
- NNDSVD/NNDSVDa 在乘法更新中可能遇到结构零锁定问题。
- 大规模矩阵性能与长期运行稳定性尚未进行系统评估。
- Topic Modeling 示例使用小型固定语料，主要用于展示算法流程，不代表完整 NLP 系统。
- Frobenius 训练要求非零输入的平方范数落在正常双精度范围内，否则返回 `NumericalError`。全零矩阵仍然合法。预测时会单独缩放极小的行，并将系数还原到原始量级。范数和重构误差使用缩放平方和计算，平方损失仍受双精度表示范围限制。

## 参考文献

- Lee & Seung：非负矩阵分解与乘法更新算法。
- Hsieh & Dhillon：非负矩阵分解的循环坐标下降算法。
- Boutsidis & Gallopoulos：NNDSVD 初始化方法。
- Hoyer：非负矩阵分解与稀疏性度量。
- scikit-learn：NMF API 与独立数值参考。

## 许可证

[Apache License 2.0](LICENSE)
