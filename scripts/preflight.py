#!/usr/bin/env python3
"""零号检查：能不能开始训练（preflight.py）

在装环境、下数据之前，先跑这个。它回答一个问题：
    「我现在到底能不能训练？」

会在你的电脑上检查：
  1. Python / PyTorch / CUDA 是否可用
  2. 显存和内存够不够
  3. 官方权重拿不拿得到（决定是「微调」还是「从头训」）
  4. 磁盘空间

用法：
    python scripts/preflight.py

退出码：0=可以开始，1=有阻塞项（会明确告诉你缺什么）
"""
import os
import platform
import shutil
import subprocess
import sys

MIN_PY = (3, 9)
MIN_RAM_GB = 4.0
MIN_DISK_GB = 20.0


def line(k, v, ok=None):
    mark = "" if ok is None else ("  [OK] " if ok else "  [!!] ")
    print(f"{mark}{k:<26s} {v}")


def check_python():
    v = sys.version_info
    ok = v >= MIN_PY
    line("Python", f"{v.major}.{v.minor}.{v.micro}", ok)
    return ok


def check_torch():
    try:
        import torch
        avail = torch.cuda.is_available()
        if avail:
            name = torch.cuda.get_device_name(0)
            total = torch.cuda.get_device_properties(0).total_memory / 1024**3
            line("PyTorch", torch.__version__, True)
            line("GPU", f"{name} ({total:.1f} GB)", True)
            return True, total
        else:
            # 核显也走 CPU 路径
            line("PyTorch", f"{torch.__version__} (无 CUDA)", True)
            line("GPU", "无独显，将使用 CPU（慢但能跑）", None)
            return True, 0.0
    except ImportError:
        line("PyTorch", "未安装", False)
        return False, 0.0


def check_ram():
    try:
        if platform.system() == "Linux":
            with open("/proc/meminfo") as f:
                for l in f:
                    if l.startswith("MemTotal"):
                        gb = int(l.split()[1]) / 1024**2
                        line("内存", f"{gb:.1f} GB", gb >= MIN_RAM_GB)
                        return gb
        elif platform.system() == "Windows":
            r = subprocess.run(["wmic", "computersystem", "get", "TotalPhysicalMemory"],
                               capture_output=True, text=True)
            gb = int(r.stdout.split()[-1]) / 1024**3
            line("内存", f"{gb:.1f} GB", gb >= MIN_RAM_GB)
            return gb
        elif platform.system() == "Darwin":
            r = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True)
            gb = int(r.stdout.strip()) / 1024**3
            line("内存", f"{gb:.1f} GB (Apple Silicon 核显共享)", gb >= MIN_RAM_GB)
            return gb
    except Exception as e:
        line("内存", f"读取失败: {e}", None)
    return 0.0


def check_disk():
    total, used, free = shutil.disk_usage(".")
    gb = free / 1024**3
    line("可用磁盘", f"{gb:.1f} GB", gb >= MIN_DISK_GB)
    return gb


def check_weights():
    """官方权重要不要单独下？这是决定训练路线的前提。"""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cands = []
    for root, _, files in os.walk(os.path.join(here, "models")):
        for f in files:
            if f.endswith((".pth", ".ckpt", ".onnx")):
                cands.append(os.path.join(root, f))
    if cands:
        line("本地权重", f"找到 {len(cands)} 个", True)
        for c in cands[:3]:
            print(f"      {os.path.basename(c)}  {os.path.getsize(c)/1024**2:.1f} MB")
        return True
    line("本地权重", "没有（见下面 A/B 两条路线）", None)
    return False


def main():
    print("=" * 62)
    print(" 零号检查：能不能开始训练")
    print("=" * 62)
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    py_ok = check_python()
    torch_ok, vram = check_torch()
    ram = check_ram()
    disk = check_disk()
    has_weights = check_weights()

    print()
    print("=" * 62)
    blocking = []
    if not py_ok:
        blocking.append("Python 版本太低，需要 3.9+")
    if not torch_ok:
        blocking.append("PyTorch 没装：pip install torch torchaudio")
    if ram < MIN_RAM_GB:
        blocking.append(f"内存不足 {MIN_RAM_GB}GB")
    if disk < MIN_DISK_GB:
        blocking.append(f"磁盘不足 {MIN_DISK_GB}GB")

    if blocking:
        print(" 有阻塞项，先解决：")
        for b in blocking:
            print(f"   - {b}")
        print()
        print(" 装 PyTorch（核显/CPU 版，小一点）：")
        print("   pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu")
        print(" 有 N 卡的话用 CUDA 版更快，见 README。")
        return 1

    print(" 环境没问题。接下来做权重这一步：")
    print()
    if has_weights:
        print("   ✅ 已有权重 → 走【路线 A：微调】")
        print("      用现有权重再训几十轮，几小时。见 docs/02-finetune.md")
    else:
        print("   ⚠️  没有权重，两条路选一条：")
        print()
        print("   【路线 A：微调】先弄到原始 .pth 权重")
        print("      - 来源 1：官方 repo 的 Releases 页")
        print("      - 来源 2：UVR 项目里存有 kuielab 系列权重")
        print("      拿到后放 models/ 目录，再跑一次本脚本")
        print("      优点：几十轮就见效，核显几小时")
        print()
        print("   【路线 B：从头训】不需要权重，但很慢")
        print("      - 需要 MUSDB18 数据集（要申请，不能直接下）")
        print("      - 400 轮，核显约 3 天，云端 4090 约 30 小时")
        print("      - 见 docs/03-train-from-scratch.md")
    print()
    print(" 详细步骤：docs/01-setup.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
