#!/usr/bin/env python3
"""
渲染脚本: 尝试使用 mermaid-cli (mmdc) 将 Mermaid 源文件渲染为 SVG/PNG。
如果未安装 mmdc，会输出如何安装与手动渲染的说明。

用法:
  python render_diagram.py 随机森林训练流程.mmd 随机森林训练流程.svg
"""
import sys
import shutil
import subprocess
from pathlib import Path


def main():
    if len(sys.argv) < 3:
        print("Usage: python render_diagram.py input.mmd output.svg")
        return

    in_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])

    if not in_path.exists():
        print(f"输入文件不存在: {in_path}")
        return

    mmdc = shutil.which("mmdc")
    if mmdc:
        cmd = [mmdc, "-i", str(in_path), "-o", str(out_path)]
        print("执行:", " ".join(cmd))
        subprocess.run(cmd)
        print("渲染完成:", out_path)
    else:
        print("未检测到 mermaid-cli (mmdc)。请先安装：")
        print("  npm install -g @mermaid-js/mermaid-cli")
        print("或在支持 Mermaid 的编辑器/工具中打开 .mmd 文件并导出为 SVG/PNG。")


if __name__ == '__main__':
    main()
