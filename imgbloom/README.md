# imgbloom

## 题面（可直接粘贴）

泛光（阈值 + 多级降采样 + 合成）。约束：阈值提取只保留高亮（≤1e-12）；每级降采样为 2x2 面积平均（≤1e-12）；多级权重和为 1（≤1e-12）；合成后未超阈值像素差 ≤1e-12；总能量守恒（≤1%）；100 万像素不超过 900 ms；非法级数可区分报错。 工作目录为仓库内的 imgbloom/。 验收：cd imgbloom && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgbloom && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
