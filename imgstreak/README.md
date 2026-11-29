# imgstreak

## 题面（可直接粘贴）

光晕条纹（方向卷积 + 衰减）。约束：条纹为沿指定方向的指数衰减卷积且核和为 1（≤1e-12）；条纹长度与衰减常数解析对应（≤1e-9）；角度 0 与 90 度结果正交对称（≤1e-9）；强度 0 恒等（≤1e-12）；100 万像素不超过 800 ms；非法长度可区分报错。 工作目录为仓库内的 imgstreak/。 验收：cd imgstreak && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgstreak && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
