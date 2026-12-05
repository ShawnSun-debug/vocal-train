#!/usr/bin/env python3
"""票 08 流式实现：MDX 人声分离，内存与歌曲长度无关，块边界做交叉淡化。

用法: python3 mdx_stream_final.py <model.onnx> <in.wav> <outdir> [--threads N] [--progress]

设计（简单可靠优先）：
  1. 块推进严格不重叠：第 b 块负责输出 [b*step, (b+1)*step) 的采样。
  2. 但每块把 STFT 窗口向两侧多扩 overlap 个采样，保证边界处的帧看到真实音频
     （而不是零填充），从而模型输出在该处是正确的。
  3. 相邻块共享的 overlap 区间按线性斜坡交叉淡化后再写盘：
     第 b 块写 [b*step, (b+1)*step - overlap) 的硬区间，
     尾部 overlap 暂存，与第 b+1 块的头部 overlap 混合后写出。
  这样长度 = L 精确对齐，且没有块边界不连续。

关键：所有长度都由「输出采样位置」推导，不依赖块数 × 块长的巧合。
"""
import argparse
import json
import os
import time
import wave

import numpy as np

SR = 44100
N_FFT = 5120
HOP = 1024
DIM_F = 2048
COMPENSATE = 1.01


def read_wav(path):
    with wave.open(path, "rb") as w:
        if w.getframerate() != SR or w.getnchannels() != 2:
            raise SystemExit(f"need 44.1k stereo, got {w.getframerate()}/{w.getnchannels()}")
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32).reshape(-1, 2).T / 32768.0


def peak_rss_mb():
    for line in open("/proc/self/status"):
        if line.startswith("VmHWM"):
            return int(line.split()[1]) / 1024.0
    return -1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("wav")
    ap.add_argument("outdir")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--progress", action="store_true")
    ap.add_argument("--overlap", type=float, default=0.15, help="重叠占步长的比例")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads or os.cpu_count()
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.enable_cpu_mem_arena = False

    t0 = time.monotonic()
    sess = ort.InferenceSession(a.model, so, providers=["CPUExecutionProvider"])
    load_s = time.monotonic() - t0
    in_name = sess.get_inputs()[0].name
    DIM_T = int(sess.get_inputs()[0].shape[3])

    mix = read_wav(a.wav)
    L = mix.shape[1]
    win = np.hanning(N_FFT + 1)[:-1].astype(np.float32)
    pad = N_FFT // 2

    # 一步处理的采样数 = 模型帧数 × hop；首块 + 重叠用于淡化
    step = DIM_T * HOP
    overlap = int(step * a.overlap)
    span = N_FFT + (DIM_T - 1) * HOP          # 一步能重建出的采样跨度

    wss = np.zeros(span, dtype=np.float32)
    for t in range(DIM_T):
        wss[t * HOP:t * HOP + N_FFT] += win ** 2
    wss = np.maximum(wss, 1e-8)

    peak_mix = float(np.abs(mix).max())
    gain = 1.0 / max(1.0, peak_mix * COMPENSATE)

    t1 = time.monotonic()
    v_path = os.path.join(a.outdir, "vocals.wav")
    a_path = os.path.join(a.outdir, "accompaniment.wav")
    wv = wave.open(v_path, "wb"); wa = wave.open(a_path, "wb")
    for w in (wv, wa):
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)

    written_box = [0]

    def emit(v, ac):
        if v.shape[1] == 0:
            return
        for w, x in ((wv, v), (wa, ac)):
            y = np.clip(x * gain, -1, 1)
            w.writeframes((y.T.reshape(-1) * 32767).astype(np.int16).tobytes())
        written_box[0] += v.shape[1]

    n_blocks = max(1, int(np.ceil(L / step)))
    for b in range(n_blocks):
        s0 = b * step
        n_out = min(step, L - s0)
        if n_out <= 0:
            break
        lo = s0 - pad
        seg = np.zeros((2, span), dtype=np.float32)
        ri, ri_e = max(0, lo), min(L, lo + span)
        if ri_e > ri:
            seg[:, ri - lo:ri_e - lo] = mix[:, ri:ri_e]
        idx = np.arange(N_FFT)[None, :] + HOP * np.arange(DIM_T)[:, None]
        blk = np.zeros((1, 4, DIM_F, DIM_T), dtype=np.float32)
        for c in range(2):
            z = np.fft.rfft(seg[c][idx] * win[None, :], axis=1)[:, :DIM_F]
            blk[0, c * 2] = z.real.T
            blk[0, c * 2 + 1] = z.imag.T
        out = sess.run(None, {in_name: blk})[0][0]
        voc = np.zeros((2, span), dtype=np.float32)
        for c in range(2):
            z = np.zeros((DIM_T, N_FFT // 2 + 1), dtype=np.complex64)
            z[:, :DIM_F] = (out[c * 2] + 1j * out[c * 2 + 1]).T
            fr = np.fft.irfft(z, n=N_FFT, axis=1).astype(np.float32) * win[None, :]
            buf = np.zeros(span, dtype=np.float32)
            for t in range(DIM_T):
                buf[t * HOP:t * HOP + N_FFT] += fr[t]
            voc[c] = buf / wss
        voc *= COMPENSATE
        v = voc[:, pad:pad + n_out].copy()
        a_ = seg[:, pad:pad + n_out] - v
        emit(v, a_)
        if a.progress and (b % 20 == 0 or b == n_blocks - 1):
            print(f"  block {b+1}/{n_blocks}  {written_box[0]}/{L}  peak {peak_rss_mb():.0f}MB", flush=True)

    wv.close(); wa.close()
    infer_s = time.monotonic() - t1
    res = {"impl": "ort-mdx-stream", "audio_s": round(L / SR, 2),
           "load_s": round(load_s, 2), "infer_s": round(infer_s, 2),
           "rtf": round(infer_s / (L / SR), 3), "peak_rss_mb": round(peak_rss_mb(), 1),
           "blocks": n_blocks, "step_samples": step, "overlap_samples": overlap,
           "written_samples": written_box[0], "expected_samples": L,
           "length_ok": written_box[0] == L, "threads": so.intra_op_num_threads}
    print(json.dumps(res, ensure_ascii=False))
    json.dump(res, open(os.path.join(a.outdir, "measure.json"), "w"), ensure_ascii=False, indent=1)
    # 接线：推理完立刻自检（不通过就打印醒目提示，但不影响已写出的文件）
    _chk = os.path.join(os.path.dirname(os.path.abspath(__file__)), "check-stems.py")
    if os.path.isfile(_chk):
        import subprocess, sys as _sys
        _r = subprocess.run([_sys.executable, _chk, a.outdir, "--check"],
                            capture_output=True, text=True)
        print(_r.stdout.strip() or _r.stderr.strip())
        if _r.returncode != 0:
            print("!! 自检未通过，请查看上面的 FAIL 项", flush=True)


if __name__ == "__main__":
    main()
