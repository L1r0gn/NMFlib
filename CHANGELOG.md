# 更新记录

## 0.1.5（2026-12-19）

- MU 和 CD 的 Frobenius 训练增加一次收敛确认，避免单步平台触发早停。固定 H 推理排除零支撑列带来的常数干扰。
- NNDSVD 和 NNDSVDa 使用缩放范数。正则项只累计启用的部分，KL 散度在乘回大数前合并线性项，减少中间溢出。

## 0.1.4（2026-12-18）

- **不兼容变更**：包外无法再访问 `Matrix.data`。将 `m.data[i * m.cols() + j]` 的读写分别改为 `m.get(i, j)` 和 `m.set(i, j, value)`，并处理返回的 `Result`。批量读取用 `m.to_array()` 获取行优先的独立副本。修改副本不会写回矩阵，批量修改后可用 `Matrix::new(m.rows(), m.cols(), entries)` 创建新矩阵。
- 修复 MU + KL 在启用 L2 时可能出现的目标上升和收敛误判。训练和固定 H 的 `transform` 现在求解含 L2 惩罚的标量二次方程。默认容差和迭代上限不变。新增[解析解、驻点和目标下降回归](src/kl_l2_test.mbt)。
- CI 重新生成并核对公共接口快照，防止意外公开矩阵存储字段。
- scikit-learn smoke 现在检查六条结果的完整性、拟合状态和指标有效性。NMFlib 上报的重构误差缺失或非有限时，即使独立复算值有限，检查也会失败并保留诊断。

## 0.1.3

- `Matrix::new` 复制输入数组。修改原数组或矩阵时，另一方的数据保持不变。
- `matmul`、`matmul_at_b` 和 `matmul_a_bt` 在分配前检查输出尺寸。元素数超出 Int32 范围时返回 `InvalidMatrixShape`，乘积含非有限值时返回 `NumericalError`。两处修复均有[回归测试](src/matrix_test.mbt)。
- [主题建模示例](examples/topic_modeling/README.md)新增可离线运行的 Wikidata 短文本和留出文档推理，保留原合成语料。公共 API 不变。
