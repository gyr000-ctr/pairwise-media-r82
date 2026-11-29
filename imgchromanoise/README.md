# imgchromanoise

## 题面（可直接粘贴）

色度降噪（YCbCr 域 + 保亮度）。约束：只在 chroma 通道去噪，亮度严格不变（≤1e-12）；色度噪声标准差下降 ≥50% 而色边位置不移动（≤0.5 像素）；往返 YCbCr 变换 ≤1e-6；强度 0 恒等；100 万像素不超过 800 ms；非法强度可区分报错。 工作目录为仓库内的 imgchromanoise/。 验收：cd imgchromanoise && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgchromanoise && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
