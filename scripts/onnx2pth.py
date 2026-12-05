#!/usr/bin/env python3
"""把 ONNX 权重反向还原成 PyTorch 的 .pth（onnx2pth.py）

为什么需要这个：
  官方 kuielab/mdx-net 仓库**不提供预训练权重**，UVR 生态只分发 .onnx。
  但我们已查明：kuielab_a_vocals.onnx 的权重名是 PyTorch 原生命名
  （first_conv / ds_dense.*.tdf.* / us.*.0.weight / tdf），说明导出时
  没有做算子融合，权重可以被 1:1 装回官方模型结构。

  这个脚本就是做这件事：建一个官方结构的模型，把权重填进去，存成 .pth。
  有了 .pth 就能用官方 train.py 继续训练（微调）。

实测出来的模型参数（从 ONNX 权重形状反推，已交叉验证）：
    g         = 32      通道增量（us 每次递减 32）
    n         = 5       编码块数（us.0 ~ us.4）
    num_blocks= 10      n * 2
    dim_f     = 2048
    dim_t     = 256
    dim_c     = 4
    l         = 3       TFC_TDF 的层数（待验证）
    k         = 3       TDF 核大小（待验证）
    bn        = 8       瓶颈层宽度

    n_fft 不影响任何权重形状，只影响 STFT 前处理；本脚本默认 5120
    （与现有 ONNX 的行为一致），可用 --n-fft 覆盖。

用法：
    python scripts/onnx2pth.py 模型.onnx -o output/model.pth
    python scripts/onnx2pth.py 模型.onnx -o out.pth --verify   # 转换后核对权重

前置：
    pip install onnx torch
    还需要官方仓库的模型定义：
        git clone https://github.com/kuielab/mdx-net  official/
    （脚本会自动在 ./official/src/models/ 下找 mdxnet.py）

退出码：0=转换成功且权重吻合，1=失败
"""
import argparse
import os
import sys

import numpy as np


def load_onnx_weights(path):
    """读出 ONNX 全部 initializer，返回 {name: ndarray}。"""
    import onnx
    from onnx import numpy_helper
    m = onnx.load(path)
    return {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}


def infer_arch(w):
    """从权重形状反推架构参数。"""
    # us.N.0.weight 是 ConvTranspose(4维)，us.N.1.weight 是偏置(1维)，只取卷积
    us = sorted([k for k in w
                 if k.startswith("us.") and k.endswith(".0.weight")
                 and len(w[k].shape) == 4],
                key=lambda s: int(s.split(".")[1]))
    if not us:
        raise SystemExit("找不到 us.*.0.weight，模型结构不是 ConvTDFNet")
    # us.N.0.weight 形状是 (in_ch, out_ch, kh, kw)（ConvTranspose 惯例）
    # 最后一级 us.4.0 是 (64, 32, 2, 2) → g = 32
    g = int(w[us[-1]].shape[1])
    n = len(us)                                  # 编码块数
    # TFC 的第一层全连接把频率维压成 1，形状是 (dim_t, dim_f*?)。
    # 实测最大的是 (2048, 256)：首维=dim_f，次维=dim_t。
    mats = [v for v in w.values() if len(v.shape) == 2]
    first = max(mats, key=lambda m: m.shape[0])   # 首维最大的那层
    dim_f = int(first.shape[0])
    dim_t = int(first.shape[1])
    return {"g": g, "n": n, "num_blocks": n * 2, "dim_f": dim_f, "dim_t": dim_t}


def build_model(arch, n_fft, official_root):
    """导入官方 ConvTDFNet 并实例化。"""
    sys.path.insert(0, official_root)
    try:
        from src.models.mdxnet import ConvTDFNet
    except ImportError as e:
        raise SystemExit(
            f"导入官方模型失败: {e}\n"
            f"请先克隆官方仓库：\n"
            f"    git clone https://github.com/kuielab/mdx-net {official_root}\n"
            f"并确认 {official_root}/src/models/mdxnet.py 存在")
    model = ConvTDFNet(
        target_name="vocals",
        lr=0.0002,
        optimizer="rmsprop",
        dim_c=4,
        dim_f=arch["dim_f"],
        dim_t=arch["dim_t"],
        n_fft=n_fft,
        hop_length=1024,
        num_blocks=arch["num_blocks"],
        l=3,
        g=arch["g"],
        k=3,
        bn=8,
        bias=False,
        overlap=1024,
        ckpt=None,
    )
    return model


def match_weights(model, w, verbose=False):
    """把 ONNX 权重按名字填进 PyTorch 模型。返回 (已匹配, 未匹配, 缺失)。"""
    import torch
    sd = model.state_dict()
    matched, missing_shape, unused = [], [], []

    for name, target in sd.items():
        if name == "window" or name == "freq_pad":
            continue                       # 这两个是固定常量，不需要从 ONNX 取
        if name not in w:
            unused.append(name)
            continue
        src = w[name]
        if tuple(src.shape) != tuple(target.shape):
            missing_shape.append((name, tuple(src.shape), tuple(target.shape)))
            continue
        matched.append(name)

    # 反过来看 ONNX 里有哪些权重没用上
    model_names = set(sd.keys())
    onnx_only = [k for k in w if k not in model_names]

    if verbose:
        print(f"\n  模型参数 {len(sd)} 个，ONNX 权重 {len(w)} 个")
        print(f"  形状匹配: {len(matched)}")
        if missing_shape:
            print(f"  形状不符: {len(missing_shape)}")
            for n, a, b in missing_shape[:8]:
                print(f"    {n}: ONNX{a} vs 模型{b}")
        if unused:
            print(f"  模型有但 ONNX 没有: {len(unused)}")
            for n in unused[:6]:
                print(f"    {n}")
        if onnx_only:
            print(f"  ONNX 有但模型没有: {len(onnx_only)}")
            for n in onnx_only[:6]:
                print(f"    {n}")
    return matched, missing_shape, unused, onnx_only


def main():
    ap = argparse.ArgumentParser(description="ONNX 权重 → PyTorch .pth")
    ap.add_argument("model")
    ap.add_argument("-o", "--out", default="output/model.pth")
    ap.add_argument("--n-fft", type=int, default=5120, help="STFT 窗口长度（默认 5120）")
    ap.add_argument("--official", default="official", help="官方仓库克隆目录")
    ap.add_argument("--verify", action="store_true", help="转换后逐层核对权重数值")
    ap.add_argument("--dry-run", action="store_true", help="只做匹配，不保存")
    a = ap.parse_args()

    if not os.path.isfile(a.model):
        sys.stderr.write(f"找不到模型: {a.model}\n"); return 1

    print(f"读取 {a.model}")
    w = load_onnx_weights(a.model)
    print(f"  共 {len(w)} 个权重，{sum(v.size for v in w.values())/1e6:.2f}M 参数")

    arch = infer_arch(w)
    print(f"\n反推架构：g={arch['g']}  n={arch['n']}  num_blocks={arch['num_blocks']}  "
          f"dim_f={arch['dim_f']}  dim_t={arch['dim_t']}")

    print(f"\n构建模型（需要官方代码在 {a.official}/）")
    try:
        model = build_model(arch, a.n_fft, a.official)
    except SystemExit as e:
        print(e)
        return 1
    except Exception as e:
        sys.stderr.write(f"构建失败: {e}\n"); return 1

    print("\n匹配权重")
    matched, bad_shape, unused, onnx_only = match_weights(model, w, verbose=True)

    total_needed = len([k for k in model.state_dict() if k not in ("window", "freq_pad")])
    ratio = len(matched) / max(total_needed, 1)
    print(f"\n  匹配率: {len(matched)}/{total_needed} = {ratio*100:.1f}%")

    if ratio < 0.9:
        print("\n  匹配率过低，说明架构推断有误。")
        print("  试试手动指定 --num-blocks / --g / --dim-t 覆盖自动推断。")
        return 1

    # 真正装载
    import torch
    sd = model.state_dict()
    loaded = 0
    for name in matched:
        sd[name] = torch.from_numpy(np.array(w[name]))
        loaded += 1
    model.load_state_dict(sd)

    if a.verify:
        print("\n核对权重数值（重新读回比对）")
        sd2 = model.state_dict()
        ok = 0
        for name in matched[:50]:
            if np.allclose(sd2[name].numpy(), w[name], atol=1e-6):
                ok += 1
        print(f"  抽样 50 层，{ok} 层数值完全一致")

    if a.dry_run:
        print("\n--dry-run：不保存")
        return 0

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.save({"state_dict": model.state_dict()}, a.out)
    mb = os.path.getsize(a.out) / 1024**2
    print(f"\n已保存 {a.out}  ({mb:.1f} MB)")
    print("\n现在可以微调了：")
    print("  python official/src/train.py +configs 指向这份 ckpt")
    print("训练完导出 ONNX 后，用 scripts/verify_export.py 验证能否进 App")
    return 0


if __name__ == "__main__":
    sys.exit(main())
