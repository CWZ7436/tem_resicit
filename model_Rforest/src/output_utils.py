import os
import shutil


def _replace_dir_with_copy(src_dir, dst_dir):
    if os.path.exists(dst_dir):
        shutil.rmtree(dst_dir)
    shutil.copytree(src_dir, dst_dir)


def refresh_latest_shortcuts(run_output_dir, output_root, script_name):
    """将本次版本目录按照 output/latest/script_name 的规范覆盖同步"""
    unified_latest_dir = os.path.join(output_root, "latest", script_name)

    os.makedirs(os.path.dirname(unified_latest_dir), exist_ok=True)
    _replace_dir_with_copy(run_output_dir, unified_latest_dir)

    # 同时也记录一下最新版本号文本（需确保路径存在）
    script_root_dir = os.path.join(output_root, script_name)
    os.makedirs(script_root_dir, exist_ok=True)
    latest_ver = os.path.basename(os.path.normpath(run_output_dir))
    with open(os.path.join(script_root_dir, "LATEST_VERSION.txt"), "w", encoding="utf-8") as f:
        f.write(latest_ver)

    print(f"[{script_name}] 版本同步完成，下游可直接读取: {unified_latest_dir}")

# def output_save():
