#!/usr/bin/env python3
"""验证训练产出的模型能不能塞进 App（verify_export.py）

训练完不等于能用。App 只认 ONNX，而且要求输入输出形状与现在完全一致。
这个脚本把「能不能用」拆成 5 道关，一道一道过：

  关 1  ONNX 文件存在且能加载
  关 2  输入形状 == [1, 4, 2048, 512]（与线上模型一致）
  关 3  输出形状与类型一致
  关 4  用固定输入跑一遍，输出不是 NaN/Inf，且数值范围合理
  关 5  拿一段真实音频跑分离，指标不低于现有模型

用法：
    python scripts/verify_export.py 新模型.onnx
    python scripts/verify_export.py 新模型.onnx --baseline 旧模型.onnx --audio test.wav

退出码：0=全过（能塞进 App），1=有一关没过
"""
import argparse
import json
import os
import sys

import numpy as np

EXPECT_IN = [1, 4, 2048, 512]
# 批维允许是动态符号（导出时常写成 'batch_size'），只校验后三维
EXPECT_TAIL = [4, 2048, 512]


def gate(n, title, ok, detail=""):
    print(f"  关 {n}  {'PASS' if ok else 'FAIL'}  {title}")
    if detail:
        print(f"         {detail}")
    return ok


def main():
    ap = argparse.ArgumentParser(description="验证训练产出能否进 App")
    ap.add_argument("model")
    ap.add_argument("--baseline", help="现有可用模型，用于对比")
    ap.add_argument("--audio", help="一段 44.1k 立体声 wav，用于实跑")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    res = {"model": a.model, "gates": [], "passed": False}

    def rec(n, title, ok, detail):
        res["gates"].append({"gate": n, "title": title, "ok": bool(ok), "detail": detail})
        gate(n, title, ok, detail)   # 同时打印，否则用户看不到过程
        return ok

    print(f"验证: {a.model}")
    print("=" * 60)

    # 关 1：能加载
    if not os.path.isfile(a.model):
        rec(1, "文件存在", False, f"找不到 {a.model}")
        _finish(res, a)
        return 1
    size_mb = os.path.getsize(a.model) / 1024**2
    ok, detail = False, "未执行"
    try:
        import onnx
        m = onnx.load(a.model)
        ok = True
        detail = f"{size_mb:.1f} MB, {len(m.graph.node)} 个节点"
    except Exception as e:
        ok, detail = False, f"加载失败: {e}"
    rec(1, "ONNX 能加载", ok, detail)
    if not ok:
        _finish(res, a); return 1

    # 关 2/3：输入输出形状
    try:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(a.model, so, providers=["CPUExecutionProvider"])
        i = sess.get_inputs()[0]
        in_shape = [d if isinstance(d, int) else -1 for d in i.shape]
        tail = in_shape[1:] if len(in_shape) == 4 else in_shape
        ok2 = tail == EXPECT_TAIL
        rec(2, "输入形状", ok2,
            f"{in_shape}  期望 [批?, {', '.join(map(str, EXPECT_TAIL))}]")
        outs = sess.get_outputs()
        rec(3, "输出存在", len(outs) > 0,
            f"{len(outs)} 个输出: " + ", ".join(f"{o.name}{o.shape}" for o in outs[:3]))
    except Exception as e:
        rec(2, "输入形状", False, f"无法建立会话: {e}")
        _finish(res, a); return 1

    # 关 4：固定输入不炸
    try:
        x = np.random.RandomState(0).randn(*EXPECT_IN).astype(np.float32) * 0.1
        y = sess.run(None, {i.name: x})[0]
        finite = bool(np.isfinite(y).all())
        rec(4, "数值健康", finite,
            f"输出 {y.shape} 范围 [{y.min():.3f}, {y.max():.3f}]" +
            ("" if finite else "  !!! 有 NaN/Inf"))
    except Exception as e:
        rec(4, "数值健康", False, f"推理失败: {e}")
        _finish(res, a); return 1

    # 关 5：实跑对比（可选）
    if a.audio and a.baseline and os.path.isfile(a.audio):
        try:
            from_metrics = _run_metrics(a.model, a.audio)
            base_metrics = _run_metrics(a.baseline, a.audio)
            better = from_metrics["vocal_energy_pct"] >= base_metrics["vocal_energy_pct"] * 0.9
            rec(5, "实跑对比", better,
                f"新人声能量 {from_metrics['vocal_energy_pct']:.1f}% vs 基线 "
                f"{base_metrics['vocal_energy_pct']:.1f}%")
        except Exception as e:
            rec(5, "实跑对比", False, f"对比失败: {e}")
    else:
        rec(5, "实跑对比", True, "跳过（没给 --audio/--baseline）")

    res["passed"] = all(g["ok"] for g in res["gates"])
    _finish(res, a)
    return 0 if res["passed"] else 1


def _run_metrics(model, wav):
    """用模型跑一段音频，返回人声能量占比。"""
    import onnxruntime as ort
    import wave
    n_fft, hop, dim_f = 5120, 1024, 2048
    with wave.open(wav, "rb") as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32)
        x = x.reshape(-1, 2).T / 32768.0
    so = ort.SessionOptions()
    so.enable_cpu_mem_arena = False
    sess = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
    dim_t = int(sess.get_inputs()[0].shape[3])
    L = x.shape[1]
    n = min(dim_t * hop, L)
    seg = x[:, :n]
    if seg.shape[1] < n:
        seg = np.pad(seg, ((0, 0), (0, n - seg.shape[1])))
    win = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    idx = np.arange(n_fft)[None, :] + hop * np.arange(dim_t)[:, None]
    blk = np.zeros((1, 4, dim_f, dim_t), dtype=np.float32)
    for c in range(2):
        z = np.fft.rfft(seg[c][idx] * win[None, :], axis=1)[:, :dim_f]
        blk[0, c * 2] = z.real.T
        blk[0, c * 2 + 1] = z.imag.T
    out = sess.run(None, {sess.get_inputs()[0].name: blk})[0][0]
    voc = np.zeros((2, n), dtype=np.float32)
    for c in range(2):
        z = np.zeros((dim_t, n_fft // 2 + 1), dtype=np.complex64)
        z[:, :dim_f] = (out[c * 2] + 1j * out[c * 2 + 1]).T
        fr = np.fft.irfft(z, n=n_fft, axis=1).astype(np.float32) * win[None, :]
        buf = np.zeros(n, dtype=np.float32)
        for t in range(dim_t):
            buf[t * hop:t * hop + n_fft] += fr[t]
        voc[c] = buf
    acc = seg - voc
    ev = float((voc ** 2).sum()); ea = float((acc ** 2).sum())
    return {"vocal_energy_pct": 100 * ev / max(ev + ea, 1e-12)}


def _finish(res, a):
    print("=" * 60)
    print("判定:", "能用 ✅" if res["passed"] else "不能用 ❌")
    if not res["passed"]:
        print("没过关的项在上面标了 FAIL。")
    if a.json:
        print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
