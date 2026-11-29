# imgbokeh

## 题面（可直接粘贴）

散景（圆盘核 + 能量归一）。约束：圆盘核在半径内均匀且核和为 1（≤1e-12）；高频点光源扩散后总能量守恒（≤1%）；半径单调增大时模糊度单调上升；半径 0 时恒等（≤1e-12）；100 万像素不超过 800 ms；非法半径可区分报错。 工作目录为仓库内的 imgbokeh/。 验收：cd imgbokeh && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgbokeh && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
