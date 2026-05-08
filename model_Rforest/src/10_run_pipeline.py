import os
import sys
import subprocess
from datetime import datetime

# =========================================================
# 一键自动训练评估流水线
# =========================================================
def run_script(script_name):
    """
    使用 subprocess 运行指定的脚本，并实时将控制台输出返回给用户
    """
    print(f"\n{'='*60}")
    print(f"🚀 开始执行: {script_name}")
    print(f"⏰ 时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}")
    
    # 获取当前工作目录，这里确保也是 src 目录
    cwd = os.path.dirname(os.path.abspath(__file__))
    
    try:
        # 使用 subprocess 调用 python 执行脚本
        # 这里不要截获 stdout/stderr，让它们直接往终端输出，保证 input() 暂停可见
        result = subprocess.run([sys.executable, script_name], cwd=cwd)
        
        if result.returncode != 0:
            print(f"\n❌ 错误: 脚本 {script_name} 执行失败，返回值: {result.returncode}")
            print(f"🛑 流水线已强制终止！")
            sys.exit(result.returncode)
        
        print(f"\n✅ 成功: 脚本 {script_name} 执行完毕！\n")
        
    except Exception as e:
        print(f"\n❌ 例外: 运行 {script_name} 时发生未知错误:\n{e}")
        print(f"🛑 流水线异常终止！")
        sys.exit(1)

def main():
    print(f"🌟 ['Random Forest' 训练-评估 大一统流水线起航] 🌟")
    print("您将依次执行: 06 -> 03 -> 04 -> 05 -> 07")
    
    # 定义你要按序串联运行的脚本名称（3, 4, 5, 6, 7）
    # 注: 逻辑顺序应先执行 06 (产出训练集与预测集)，接着再让其它的取读取评估
    pipeline_scripts = [
        "06_tree_model.py",         # 模型训练、特征选择、全量预测落盘
        "03_R2_evaluate.py",        # 评估精度指标，绘制 Scatter
        "04_station_r2_map.py",     # 画站点 R2 地图分布
        "05_plot_residual_hist.py", # 画残差直方图
        "07_plot_box_whisker.py"    # 画多特征(修正前后)误差箱线图
    ]
    
    for script in pipeline_scripts:
        script_path = os.path.join(os.path.dirname(__file__), script)
        if not os.path.exists(script_path):
            print(f"❌ 严重错误: 无法找到必要文件 {script_path}")
            sys.exit(1)
            
    for script in pipeline_scripts:
        run_script(script)

    print(f"\n{'='*60}")
    print("🎉 🎉 流水线全部运行完毕！所有的模型、评价标准、渲染的大图均已保存在 output/latest 中了。")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    main()
