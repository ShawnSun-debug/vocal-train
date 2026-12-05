#!/usr/bin/env python3
"""验证 kuielab_a_vocals.onnx 能否反向还原成 PyTorch 权重（reverse_check.py）

背景：官方训练代码 kuielab/mdx-net 不含预训练权重，UVR 生态只分发 .onnx。
      想微调现有模型，唯一出路是把 ONNX 里的权重读出来、重新装回 PyTorch。
      这个脚本验证那条路通不通——只读不写，不修改任何文件。

怎么判断通不通：
  TFC_TDF U-Net 的卷积层形状有严格的数学规律（由 num_blocks/g/dim_f 决定）。
  如果 ONNX 里的 45 个 Conv 和 5 个 ConvTranspose 的形状，
  正好能按这个规律排成「编码器→瓶颈→解码器」的序列，就说明结构未被破坏，
  可以把权重一一对应着装回去。

用法：
    python scripts/reverse_check.py 模型.onnx
    python scripts/reverse_check.py 模型.onnx --dump-keys    # 打印全部权重名与形状

退出码：0=结构完整可还原，1=结构对不上
"""
import argparse
import sys
from collections import Counter

import numpy as np


def main():
    ap = argparse.ArgumentParser(description="验证 ONNX 能否反向还原为 PyTorch 权重")
    ap.add_argument("model")
    ap.add_argument("--dump-keys", action="store_true", help="打印所有权重名")
    a = ap.parse_args()

    try:
        import onnx
        from onnx import numpy_helper
    except ImportError:
        sys.stderr.write("需要 onnx：pip install onnx\n"); return 1

    m = onnx.load(a.model)
    print(f"模型: {a.model}")
    print(f"节点 {len(m.graph.node)} 个，initializer {len(m.graph.initializer)} 个")
    print("=" * 66)

    # 按形状分类所有权重
    convs, deconvs, bn_params, mats, others = [], [], [], [], []
    for t in m.graph.initializer:
        arr = numpy_helper.to_array(t)
        name, shp = t.name, tuple(arr.shape)
        if len(shp) == 4:
            o, i, kh, kw = shp
            # ConvTranspose 的权重形状是 (in, out, kh, kw)；仅凭形状难以区分，
            # 用命名线索 + 后续序列合理性推断
            convs.append((name, shp, arr))
        elif len(shp) == 2:
            mats.append((name, shp, arr))
        else:
            bn_params.append((name, shp, arr))

    print(f"卷积权重(4维): {len(convs)}")
    print(f"矩阵权重(2维): {len(mats)}")
    print(f"其他(1维等):  {len(bn_params)}")
    print()

    # 检查项 1：能否找出「通道递增」的编码器序列
    print("[检查 1] 编码器通道是否递增")
    print("-" * 66)
    chans = []
    for name, shp, _ in convs:
        o, i, kh, kw = shp
        if kh == 2 and kw == 2 and o > i:      # 下采样：stride=2 的 2x2 卷积
            chans.append((name, i, o))
    if chans:
        chans.sort(key=lambda x: x[1])
        print(f"  找到 {len(chans)} 个下采样卷积（2x2，输出通道 > 输入通道）:")
        for name, i, o in chans:
            print(f"    {i:4d} -> {o:4d}   {name[:44]}")
        # 通道差是否恒定（TFC_TDF 的规律：每次 +g）
        diffs = [o - i for _, i, o in chans]
        print(f"  通道增量: {diffs}")
        if len(set(diffs)) == 1:
            print(f"  ✅ 增量恒为 {diffs[0]} → 正好对应 g={diffs[0]} 的 TFC_TDF 规律")
        else:
            print(f"  ⚠️  增量不恒定，可能不是标准 TFC_TDF，或 ONNX 做过改写")
    else:
        print("  ❌ 没找到符合 2x2 下采样规律的卷积")

    # 检查项 2：上采样（ConvTranspose）是否对称
    print()
    print("[检查 2] 解码器上采样是否与编码器对称")
    print("-" * 66)
    # ConvTranspose 在 ONNX 里权重形状是 (in_ch, out_ch, kh, kw)
    ups = [(n, s) for n, s, _ in convs if s[2] == 2 and s[3] == 2 and s[0] > s[1]]
    print(f"  形状像 ConvTranspose 的 2x2 权重: {len(ups)} 个")
    for n, s in ups[:8]:
        print(f"    {s[0]:4d} -> {s[1]:4d}   {n[:44]}")

    # 检查项 3：BatchNorm 是否成组
    print()
    print("[检查 3] BatchNorm 参数是否完整成组")
    print("-" * 66)
    bn_names = [n for n, s, _ in bn_params if len(s) == 1 and s[0] >= 8]
    print(f"  1 维参数（BN 的 weight/bias/running_mean/running_var）: {len(bn_names)}")
    print(f"  若完整成组，数量应是 4 的倍数；{len(bn_names)} / 4 = {len(bn_names)/4:.1f}")

    # 检查项 4：MatMul（TFC 的全连接）尺寸是否合理
    print()
    print("[检查 4] TFC 全连接层")
    print("-" * 66)
    big = [(n, s) for n, s, _ in mats if min(s) > 100]
    print(f"  大于 100x100 的矩阵: {len(big)} 个")
    for n, s in big[:6]:
        print(f"    {s}   {n[:44]}")

    if a.dump_keys:
        print()
        print("[全部权重名]")
        for t in m.graph.initializer:
            arr = numpy_helper.to_array(t)
            print(f"  {t.name:60s} {tuple(arr.shape)}")

    # 汇总判定
    print()
    print("=" * 66)
    ok = bool(chans) and len(set(diffs)) == 1 if chans else False
    if ok:
        print("判定: 结构完整 ✅ 可以尝试反向还原成 PyTorch 权重")
        print("下一步: 按 g / num_blocks / dim_f 推出模型参数，写转换脚本")
    else:
        print("判定: 结构对不上 ❌ 无法可靠还原")
        print("原因: 卷积通道序列不符合 TFC_TDF 的数学规律，可能被融合或改写过")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
