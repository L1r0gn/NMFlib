# 更新记录

## 0.1.3

- `Matrix::new` 复制输入数组。修改原数组或矩阵时，另一方的数据保持不变。
- `matmul`、`matmul_at_b` 和 `matmul_a_bt` 在分配前检查输出尺寸。元素数超出 Int32 范围时返回 `InvalidMatrixShape`，乘积含非有限值时返回 `NumericalError`。两处修复均有[回归测试](src/matrix_test.mbt)。
- [主题建模示例](examples/topic_modeling/README.md)新增可离线运行的 Wikidata 短文本和留出文档推理，保留原合成语料。公共 API 不变。
