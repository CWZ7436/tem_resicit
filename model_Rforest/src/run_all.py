import os
import sys
import subprocess
from datetime import datetime

# =========================================================
# 一键自动训练评估流水线 (Random Forest)
# =========================================================
def run_script(script_name):
    """
    使用 subprocess 运行指定的脚本，并实时将控制台输出返回给用户
    """
    print(f"\n{'='*60}")
    print(f"🚀 开始执行: {script_name}")
    print(f"⏰ 时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}")
    
    cwd = os.path.dirname(os.path.abspath(__file__))
    
    try:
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
    print(f"🌟 ['Random Forest' 工业级规范流水线] 🌟")
    print("您将依次执行核心机器学习模块。注: 00_build_raw_data.py(生成合并数据集)如果未执行，请提前手动执行。")
    
    pipeline_scripts = [
        "01_prepare_data.py",           # 数据集切分、防止数据泄漏
        "01_5_feature_selection.py",    # 预训练，基于重要性过滤无用特征，剥离 site
        "02_train_model.py",            # 正式训练
        "03_evaluate.py",               # 评估精度指标，绘制 Scatter、Residual Histogram 和特征重要性
        "04_station_r2_map.py",         # 画站点 R2 地图分布
        "05_station_improvement_map.py" # 画预测提升率热力图 
    ]
    
    for script in pipeline_scripts:
        script_path = os.path.join(os.path.dirname(__file__), script)
        if not os.path.exists(script_path):
            print(f"❌ 严重错误: 无法找到必要文件 {script_path}")
            sys.exit(1)
            
    for script in pipeline_scripts:
        run_script(script)

    print(f"\n{'='*60}")
    print("🎉 🎉 流水线全部运行完毕！所有的模型、评价指标、渲染的大图均已保存在 ./output 目录中了。")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    main()