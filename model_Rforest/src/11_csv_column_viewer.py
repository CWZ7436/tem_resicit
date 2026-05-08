import tkinter as tk
from tkinter import filedialog, messagebox
import pandas as pd

def load_csv():
    # 打开文件选择对话框
    filepath = filedialog.askopenfilename(
        title="选择 CSV 文件",
        filetypes=(("CSV 文件", "*.csv"), ("所有文件", "*.*"))
    )
    
    if not filepath:
        return
    
    try:
        # 为了极速读取，不管文件多大，我们只读取前0行（只获取表头）
        df = pd.read_csv(filepath, nrows=0)
        columns = df.columns.tolist()
        
        # 清空文本框
        text_area.delete(1.0, tk.END)
        
        # 写入文件信息与列数
        text_area.insert(tk.END, f"📁 文件路径: {filepath}\n")
        text_area.insert(tk.END, f"📊 总列数: {len(columns)} 列\n")
        text_area.insert(tk.END, "=" * 50 + "\n\n")
        
        # 遍历并写入所有列名
        for i, col in enumerate(columns):
            # 格式化输出，左对齐，方便观看
            text_area.insert(tk.END, f"{i+1:03d} | {col}\n")
            
    except Exception as e:
        messagebox.showerror("读取错误", f"无法读取该文件:\n{e}")

# 创建主窗口
root = tk.Tk()
root.title("CSV 特征/列名快速查看器")
root.geometry("450x650")

# 顶部的操作按钮
btn_open = tk.Button(
    root, 
    text="📂 点击选择 CSV 文件", 
    command=load_csv, 
    font=("Microsoft YaHei", 12, "bold"), 
    bg="#f0f8ff",
    padx=10,
    pady=5
)
btn_open.pack(pady=15)

# 为文本框添加滚动条
frame = tk.Frame(root)
frame.pack(expand=True, fill=tk.BOTH, padx=15, pady=(0, 15))

scrollbar = tk.Scrollbar(frame)
scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

# 文本展示区域
text_area = tk.Text(
    frame, 
    font=("Consolas", 11), 
    yscrollcommand=scrollbar.set,
    bg="#2b2b2b",       # 背景护眼深色
    fg="#a9b7c6",       # 字体颜色
    insertbackground="white"
)
text_area.pack(side=tk.LEFT, expand=True, fill=tk.BOTH)
scrollbar.config(command=text_area.yview)

# 启动 GUI 主循环
root.mainloop()
