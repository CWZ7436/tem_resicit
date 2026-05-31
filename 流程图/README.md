# 随机森林训练流程图

文件说明：

- `随机森林训练流程.mmd` — Mermaid 源文件，描述从原始小时数据到模型训练与保存的完整流水线。
- `render_diagram.py` — 尝试使用 `mermaid-cli (mmdc)` 将 `.mmd` 渲染为 `svg`/`png` 的脚本。

如何渲染为图片：

1. 推荐（需要 Node.js + npm）：安装 mermaid-cli

```bash
npm install -g @mermaid-js/mermaid-cli
python render_diagram.py 随机森林训练流程.mmd 随机森林训练流程.svg
```

2. 不想安装：在支持 Mermaid 的编辑器（如 VS Code + Mermaid Preview）中打开 `随机森林训练流程.mmd`，然后导出为 SVG/PNG。

3. 若需我代为渲染并保存为 SVG，请回复确认，我会尝试在本环境渲染并把 `随机森林训练流程.svg` 放入此目录。
