---
title: 博客开张：这里会写些什么
description: 第一篇文章，同时演示 Markdown、代码高亮和公式的效果。
date: 2026-12-09
tags: [meta]
lang: zh
---

这个博客用 [Astro](https://astro.build) 生成，push 到 `main` 后由 GitHub Actions 自动构建并发布到 GitHub Pages。

## 写作方式

在 `src/content/blog/` 下新建一个 `.md` 文件，文件名就是网址，例如 `hello-world.md` 对应 `/blog/hello-world/`。frontmatter 里在 `draft: true` 的文章只在本地预览中出现，不会发布。

## 公式

行内公式：$\mathcal{L} = -\sum_i \log p_\theta(y_i \mid x, y_{<i})$。

独立公式：

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V
$$

## 代码

```python
import torch

def kl(p_logits: torch.Tensor, q_logits: torch.Tensor) -> torch.Tensor:
    p = p_logits.log_softmax(-1)
    q = q_logits.log_softmax(-1)
    return (p.exp() * (p - q)).sum(-1).mean()
```

> 引用块和表格也都有样式。

| 方向 | 关注点 |
|---|---|
| 多模态理解 | 视觉信息在模型内部如何形成与使用 |
| 智能体后训练 | 真实交互中的稳健性与效率 |
| 世界模型 | 捕获物理规律的视觉表征 |
