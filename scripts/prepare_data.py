#!/usr/bin/env python3
"""准备训练数据（prepare_data.py）

把一批歌曲转成「原曲 + 人声」配对，供微调使用。

两种来源（--mode）：

  distill（自蒸馏，默认）
      用现有的 kuielab_a_vocals 模型把歌分离一遍，人声输出当作「标准答案」。
      优点：你有多少歌就能生成多少对，立刻能开始。
      缺点：**模型的错误会被原样学进去**。它只能让模型「更靠近现在这个模型的判断」，
            不会真正提高上限。适合做「风格适应」，不适合「突破性能」。

  acapella（真实配对，质量高但费劲）
      你已经有一首歌的 a cappella（无伴奏人声）和原曲，用 --vocals 指定。
      优点：这是真正干净的标准答案，微调效果显著优于自蒸馏。
      缺点：要自己收集，中文说唱的 acapella 不多。

用法：
    # 自蒸馏：从音乐目录生成配对
    python scripts/prepare_data.py --mode distill --music ~/Music/网易云整理

    # 真实配对：一首一首手动加
    python scripts/prepare_data.py --mode acapella --song 原曲.mp3 --vocals 人声.wav

输出到 data/pairs/<歌名>/{mixture.wav, vocals.wav, meta.json}
"""
import argparse
import json
import os
import subprocess
import sys
import wave

SR = 44100
CLIP_SECONDS = 11.89      # 与模型训练时的片段长度一致（512 帧 × 1024 hop / 44100）


def sh(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd[:3])}... 失败: {r.stderr[-300:]}")
    return r


def to_wav(src, dst):
    sh(["ffmpeg", "-v", "error", "-y", "-i", src, "-ac", "2", "-ar", str(SR),
        "-acodec", "pcm_s16le", dst])


def read_wav(p):
    import numpy as np
    with wave.open(p, "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype("float32").reshape(-1, 2).T


def write_wav(p, x):
    import numpy as np
    with wave.open(p, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(np.clip(x, -32768, 32767).astype(np.int16).T.tobytes())


def chop(mix, voc, outdir, seconds=CLIP_SECONDS):
    """切成等长片段，不足的丢尾部。返回片段数。"""
    import numpy as np
    n = int(seconds * SR)
    total = min(mix.shape[1], voc.shape[1])
    cnt = 0
    for i in range(0, total - n + 1, n):
        d = os.path.join(outdir, f"clip_{cnt:03d}")
        os.makedirs(d, exist_ok=True)
        write_wav(os.path.join(d, "mixture.wav"), mix[:, i:i + n])
        write_wav(os.path.join(d, "vocals.wav"), voc[:, i:i + n])
        cnt += 1
    return cnt


def separate(model, wav, outdir):
    here = os.path.dirname(os.path.abspath(__file__))
    sepr = ""
    for cand in [os.path.join(here, "mdx_stream_final.py"),
                 os.path.expanduser("~/diamusics/rust/stems-proof/scripts/mdx_stream_final.py")]:
        if os.path.isfile(cand):
            sepr = cand; break
    if not sepr:
        raise SystemExit(
            "找不到分离脚本 mdx_stream_final.py。\n"
            "请从 Diamusics 仓库复制 rust/stems-proof/scripts/ 过来，或放到 scripts/ 下。")
    sh([sys.executable, sepr, model, wav, outdir])


def main():
    ap = argparse.ArgumentParser(description="准备人声分离的训练数据")
    ap.add_argument("--mode", choices=["distill", "acapella"], default="distill")
    ap.add_argument("--music", help="音乐目录（distill 模式，递归扫描）")
    ap.add_argument("--song", help="原曲（acapella 模式）")
    ap.add_argument("--vocals", help="干净人声（acapella 模式）")
    ap.add_argument("--model", default=os.path.expanduser(
        "~/.cache/diamusics/stems/mdx/kuielab_a_vocals.onnx"))
    ap.add_argument("--limit", type=int, default=0, help="最多处理几首（0=全部）")
    ap.add_argument("--out", default="data/pairs")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(here)

    if a.mode == "acapella":
        if not (a.song and a.vocals):
            sys.stderr.write("acapella 模式需要 --song 和 --vocals\n"); return 2
        name = os.path.splitext(os.path.basename(a.song))[0][:40]
        d = os.path.join(a.out, name)
        os.makedirs(d, exist_ok=True)
        tmp = os.path.join(d, "_mix.wav")
        to_wav(a.song, tmp)
        mix = read_wav(tmp)
        voc = read_wav(a.vocals) if a.vocals.endswith(".wav") else (
            to_wav(a.vocals, os.path.join(d, "_v.wav")) or read_wav(os.path.join(d, "_v.wav")))
        cnt = chop(mix, voc, d)
        json.dump({"mode": "acapella", "source": a.song, "clips": cnt},
                  open(os.path.join(d, "meta.json"), "w"), ensure_ascii=False, indent=1)
        print(f"[acapella] {name}: {cnt} 个片段")
        return 0

    # distill
    if not a.music or not os.path.isdir(a.music):
        sys.stderr.write(f"目录不存在: {a.music}\n"); return 2
    if not os.path.isfile(a.model):
        sys.stderr.write(f"模型不存在: {a.model}\n"); return 2

    exts = (".mp3", ".flac", ".m4a", ".wav", ".ogg", ".aac")
    files = []
    for root, _, fs in os.walk(a.music):
        if os.path.basename(root).startswith("."):
            continue
        files += [os.path.join(root, f) for f in fs if f.lower().endswith(exts)]
    files.sort()
    if a.limit:
        files = files[:a.limit]
    print(f"找到 {len(files)} 首，开始自蒸馏...")

    total = 0
    for i, src in enumerate(files, 1):
        name = os.path.splitext(os.path.basename(src))[0][:40]
        d = os.path.join(a.out, name)
        if os.path.isdir(d) and os.path.isfile(os.path.join(d, "clip_000", "vocals.wav")):
            print(f"[{i}/{len(files)}] {name}: 已有，跳过")
            continue
        os.makedirs(d, exist_ok=True)
        try:
            wav = os.path.join(d, "_src.wav")
            to_wav(src, wav)
            sep = os.path.join(d, "_sep")
            separate(a.model, wav, sep)
            mix = read_wav(wav)
            voc = read_wav(os.path.join(sep, "vocals.wav"))
            cnt = chop(mix, voc, d)
            json.dump({"mode": "distill", "source": src, "clips": cnt},
                      open(os.path.join(d, "meta.json"), "w"), ensure_ascii=False, indent=1)
            for f in ("_src.wav",):
                p = os.path.join(d, f)
                if os.path.isfile(p): os.remove(p)
            import shutil; shutil.rmtree(sep, ignore_errors=True)
            total += cnt
            print(f"[{i}/{len(files)}] {name}: {cnt} 个片段（累计 {total}）", flush=True)
        except Exception as e:
            print(f"[{i}/{len(files)}] {name}: 失败 {e}", flush=True)

    print(f"\n完成。共 {total} 个片段，在 {a.out}/")
    print("提示：自蒸馏数据只能让模型「更像现在的模型」，不能突破它的上限。")
    print("     想真正提升，需要真实的 a cappella 配对（--mode acapella）。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
