# vocal-train · 人声分离模型训练仓

给 [Diamusics](../Diamusics) 训练人声分离模型的独立仓库。练好的模型以 ONNX 格式塞回 App。

**你现在只需要记住三件事：**

1. 先跑 `python scripts/preflight.py`，它会告诉你缺什么
2. 数据准备是最难的一步，不是显卡
3. 训练完必须跑 `verify_export.py`，不通就不能进 App

---

## 这是什么

Diamusics 现在用 `kuielab_a_vocals.onnx`（MDX-Net，7.42M 参数）做两轨人声分离，实测人声质量已经很好。这个仓库是为「让它更懂说唱」准备的训练环境。

模型很小——**7.42M 参数、28MB**。核显电脑就能训，不需要买显卡。真正的瓶颈是数据和耐心，不是硬件。

---

## 三步走

### 第 1 步：环境检查

```sh
python scripts/preflight.py
```

它会检查 Python、PyTorch、内存、磁盘、有没有权重，然后明确告诉你下一步做什么。

装 PyTorch：

```sh
# 没独显（核显/CPU）
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu

# 有 N 卡（换成你的 CUDA 版本）
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 第 2 步：准备数据

**这是整件事的核心难点。** 训练需要「原曲 + 干净人声」成对的数据。

两种做法，质量差很多：

| 方式 | 怎么做 | 效果 | 适合 |
| --- | --- | --- | --- |
| 自蒸馏 | 用现有模型分离，把人声当答案 | 只能让模型更像自己，**不会真正变好** | 快速跑通流程 |
| 真实 acapella | 收集无伴奏人声和原曲配对 | 真正提升 | 认真做 |

```sh
# 自蒸馏（立刻能开始，但别期待奇迹）
python scripts/prepare_data.py --mode distill --music ~/Music

# 真实配对（一首一首来，但值得）
python scripts/prepare_data.py --mode acapella --song 原曲.mp3 --vocals 人声.wav
```

**说句实话**：如果你的目标是「分得更好」，自蒸馏基本没用——它把现有模型的错误原样学进去。真要提升，得找 acapella。中文说唱的 acapella 在 B站、YouTube 上有一些，但得花时间攒。

### 第 3 步：训练与验证

训练代码用官方的 [kuielab/mdx-net](https://github.com/kuielab/mdx-net)（**MIT 许可**，可商用）。这一步要自己按官方文档搭，因为依赖和数据格式要跟你的机器对齐。

训练完先别急着塞进 App，跑这个：

```sh
python scripts/verify_export.py 你的模型.onnx --baseline 旧模型.onnx --audio 测试.wav
```

五道关全过才算能用。它会检查输入输出形状是否与 App 期望的一致（`[批, 4, 2048, 512]`），用 htdemucs 之类形状不同的模型试会被准确拦下。

---

## 目录

```
scripts/
  preflight.py      环境与权重检查，先跑这个
  prepare_data.py   生成训练配对（自蒸馏 / acapella）
  verify_export.py  验证模型能否进 App（5 道关）
  mdx_stream_final.py  推理脚本，自蒸馏时用到
data/
  raw/     原始歌曲
  pairs/   切片后的训练数据
models/    权重（.pth / .ckpt / .onnx，不入库）
output/    训练产物
```

---

## 关于许可

- 官方训练代码 `kuielab/mdx-net`：**MIT**，商用没问题
- 训练数据集 MUSDB18：**需申请**，研究用途免费，商用另议
- 现在跑的 `kuielab_a_vocals.onnx`：来自 UVR 生态，商用前需确认来源条款

**自己训的模型权重归你**，因为训练代码是 MIT、数据是你自己的或已授权的。这是自己训练的额外好处。

---

## 已知的坑

- **训练产出不等于能用**：PyTorch 权重要导出成 ONNX，形状必须对齐，否则 App 加载会崩。这是 `verify_export.py` 存在的理由。
- **核显训练时电脑会很卡**：它和 CPU 抢内存。建议睡前跑，别边训边打游戏。
- **自蒸馏是自我循环**：用模型生成数据再训同一个模型，长期做会让它越来越固执。偶尔用可以，别一直用。

---

## 关键发现：不需要从头训

查证结果（2026-12-05）：

- 官方 `kuielab/mdx-net` **不含任何预训练权重**（96 个文件，Releases 为空）
- UVR 生态里 kuielab 系列**只分发 `.onnx`**（243 个模型清单，8 个 kuielab 全是 onnx，零 pth）
- **但**：我们手上的 `kuielab_a_vocals.onnx` 权重名是 PyTorch 原生命名
  （`first_conv` / `ds_dense.0.tdf.1.bias` / `us.0.0.weight`），说明导出时没做算子融合

从权重形状反推出完整架构：

| 参数 | 值 | 来源 |
| --- | --- | --- |
| `g` | 32 | us 通道递减 192→160→...→32 |
| `n` / `num_blocks` | 5 / 10 | us.0 ~ us.4 |
| `dim_f` / `dim_t` | 2048 / 256 | TFC 全连接最大层 (2048,256) |
| `dim_c` | 4 | 输入通道 |

与官方 `ConvTDFNet_vocals.yaml` 只差 `num_blocks`（10 vs 11）。

**所以 `onnx2pth.py` 能把 ONNX 权重装回官方 PyTorch 结构**，得到可微调的起点。
不必从头训练。

## 状态

- [x] 四个脚本写好，架构推断逻辑已在手机实测通过
- [x] 查明没有官方 .pth，但 ONNX 权重可反向还原
- [ ] 在你的电脑上跑 `onnx2pth.py` 生成 `.pth`（需要先装 PyTorch + 克隆官方仓库）
- [ ] 微调训练
- [ ] 导出 ONNX 并通过 5 道关
- [ ] 塞进 App 实测
