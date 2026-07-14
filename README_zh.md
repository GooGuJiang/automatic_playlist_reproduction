# 《Automatic Playlist Sequencing and Transitions》Python 复现

本项目复现论文的两部分核心方法：

1. **播放列表排序**：把曲目映射到欧氏特征空间，在完全图上运行 HAM-1、HAM-2 或基于最小生成树的 TSP 2-近似。
2. **曲间过渡**：在两首歌的候选 downbeat 组合上计算音色、chroma、响度、人声、drop、section 六类代价，逐项 min-max 标准化后加权求和，选择总代价最小的过渡点；随后逐拍变速、等功率交叉淡化，并对旧曲使用关闭低通、对新曲使用开启低通来掩盖切点与变速瑕疵。

## 与论文完全一致的部分

- key/mode 的三维圆-of-fifths 映射，并使相邻五度与关系大小调距离相等。
- tempo 的 `log2(BPM)` 表示和 octave-invariant 单位圆表示。
- HAM-1、HAM-2 图遍历逻辑。
- metric TSP 的多项式 2-近似思路。
- 候选位置规则：Track 1 的过渡结束位于最后 25%，Track 2 的过渡开始位于最前 20%，且位置限制在 downbeat。
- 六种过渡代价、逐矩阵标准化、加权求和和 `argmin`。
- 论文公式中的逐拍 tempo 插值，以及 beat-aligned crossfade。

## 无法逐字节复现的专有组件

论文依赖 Spotify/Echo Nest 内部组件，公开论文没有提供模型参数或数据：

- CNN 输出及其训练得到的 8 维 acoustic embedding；
- Echo Nest 的 beat/downbeat/section/timbre/vocalness 分析器；
- 用户拖动播放头的 scrub 数据；
- 六类过渡代价的最终权重。

本项目使用以下开放替代：

- MFCC、spectral contrast 等统计量，经播放列表内 PCA 压缩为 8 维音色向量；也可以传入自己的 `(n_tracks, 8)` embedding。
- 优先使用 **CPJKU/beat_this** 神经网络输出 beat/downbeat；未安装该可选依赖时，`auto` 后端会明确警告并回退到 `librosa`。
- beat-synchronous 12 维 MFCC 作为过渡音色特征，CQT chroma 作为音高特征。
- 层次分段作为 section 近似。
- 在没有 scrub 数据时使用音频 novelty 作为 drop 代理；提供 scrub 数据时可运行论文描述的 median-filter 自适应阈值方法。
- 轻量 vocalness 代理；正式实验应替换为预训练 singing-voice detector 的 beat-level 概率。
- 默认六类权重相等，因为论文未披露具体数值。

因此，这是**算法级复现**，不是 Spotify 内部生产系统的数值完全复刻。

## 安装

```bash
cd automatic_playlist_reproduction
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
# 先按你的 CPU/CUDA 环境安装 PyTorch，再安装 Beat This! 集成
pip install -e ".[beat-this]"
```

首次使用 `final0` 模型时会自动下载检查点。只用 CPU 或希望减小下载量时，可以指定 `--beat-model small0`。如果暂时不安装 Beat This!，普通安装 `pip install -e .` 仍可使用 `librosa` 后端。

## Beat This! 自动节拍参数

项目通过官方 Python API `beat_this.inference.Audio2Beats` 接入模型。音频仍由本项目的 FFmpeg 解码器读取，因此 MP3 不需要先转成 WAV；同一个命令中模型只初始化一次，然后依次分析两首歌。

默认命令已经不需要填写 `--beats 32`：

```bash
autodj-repro transition "上一首.mp3" "下一首.mp3" \
  --beat-backend beat_this \
  --output transition.wav
```

程序自动计算：

1. Beat This! 输出每个 beat 和 downbeat 的秒数；
2. 用稳健的 beat 间隔中位数计算 BPM；
3. 根据 downbeat 之间相隔的 beat 数推断 3/4 或 4/4，无法确定时按论文假设回退到 4/4；
4. 将 `2、4、8` 小节转换成候选过渡拍数；默认不再把 16 小节纳入自动候选；
5. 根据两首歌的 BPM 比例限制最大长度：差异越大，允许的小节数越少；
6. 对每个候选起点使用真实 beat 时间计算最终渲染时长，并过滤局部漏拍、重复拍、异常 tempo stretch；
7. 以“接近目标秒数”为主目标，再用论文 Algorithm 1 的六特征代价选择音乐上更合适的过渡点。

因此在典型的 120 BPM、4/4 且 BPM 接近的音乐中，自动结果通常仍是 8 小节，即 32 拍；当 BPM 差较大时会自动缩短到 4 或 2 小节。例如 143 BPM 对 111 BPM 的 tempo ratio 约为 1.29，默认最多使用 2 小节。可以修改目标、硬时长上限和候选小节：

```bash
autodj-repro transition a.mp3 b.mp3 --output mix.wav \
  --beat-backend beat_this \
  --target-transition-seconds 12 \
  --max-transition-seconds 18 \
  --auto-bars 2 4 8
```


### 自动长度安全策略

旧版会把不同长度各自独立 Min-Max 标准化后的论文代价直接比较，并且时长惩罚较弱，因此某些音频会错误选择 16 小节/64 拍。新版修正为：

- 默认候选仅为 `2 4 8` 小节；
- `--max-transition-seconds 20` 是硬上限，不只是软惩罚；
- 实际渲染时长直接由两个候选区域的逐拍时间计算；
- 检查局部 beat interval、全局 BPM 与候选区域时长是否一致；
- BPM 比值大于 1.25 时，自动最多选择 2 小节；比值在 1.12～1.25 时最多选择 4 小节；
- 论文六特征代价只作为跨长度选择中的次要项，避免不同长度的归一化代价误导自动参数。

针对过渡仍显得过长的素材，可直接使用：

```bash
autodj-repro transition 1.flac 2.flac \
  --beat-backend beat_this \
  --target-transition-seconds 8 \
  --max-transition-seconds 10 \
  --auto-bars 2 4 \
  --output transition.wav
```

若确实希望关闭 BPM 差异导致的自动缩短，可添加 `--no-adaptive-tempo-cap`，但不建议用于 BPM 相差较大的曲目。

`--beat-backend auto` 是默认值：安装了 Beat This! 就使用它，否则警告后回退到 librosa。需要保证实验一定使用神经网络结果时，请显式写 `--beat-backend beat_this`。

常用 Beat This! 参数：

```bash
# 准确率优先，默认模型
--beat-model final0 --beat-device auto

# CPU/轻量模型
--beat-model small0 --beat-device cpu

# CUDA 半精度
--beat-device cuda --beat-float16
```

`--beat-dbn` 可启用 Beat This! 的 DBN 后处理，但需要额外安装兼容版本的 `madmom`。默认使用论文作者提供的 minimal postprocessing。

Beat This! 负责 beat、downbeat、BPM、meter 和自动过渡长度；它不会预测本文六个代价权重，所以权重仍保持等权默认值，或由 `--w-*` 参数人工配置。

## MP3 输入支持

当前版本可以直接读取 `.mp3`，播放列表排序和曲间过渡都无需先手动转换为 WAV：

```bash
autodj-repro sequence music/*.mp3 \
  --method ham2 --preset dance --output sequence.json

autodj-repro transition "上一首.mp3" "下一首.mp3" \
  --beat-backend beat_this --output transition.wav
```

MP3、M4A、AAC 和 Opus 默认通过 **FFmpeg** 解码为单声道浮点 PCM，再进入论文算法；WAV、FLAC、OGG 优先使用 `librosa/libsndfile`，失败时也会自动回退到 FFmpeg。项目依赖中的 `imageio-ffmpeg` 通常会提供可用的 FFmpeg；也可以安装系统 FFmpeg，或通过环境变量指定其路径：

```bash
export FFMPEG_BINARY=/path/to/ffmpeg       # Linux/macOS
set FFMPEG_BINARY=C:\ffmpeg\bin\ffmpeg.exe  # Windows CMD
```

输入路径可以包含中文和空格。当前渲染输出建议使用 `.wav`，避免再次有损压缩影响过渡质量。

## 1. 播放列表排序

复现论文评测设置：HAM-2 + acoustic/timbre 特征：

```bash
autodj-repro sequence audio/*.mp3 \
  --method ham2 \
  --preset paper_eval \
  --seed 0 \
  --beat-backend beat_this \
  --output sequence.json
```

可用方法：

- `ham1`：从固定 seed 不断接最近未访问曲目。
- `ham2`：从当前路径头或尾接入最近未访问曲目。
- `tsp_cycle`：MST preorder 的 metric-TSP 2-近似，适合循环播放。
- `tsp_path`：把上述 cycle 的最大边断开，得到线性播放顺序。

可用预设：

- `paper_eval`：只用 8 维音色 embedding，最接近论文第 3.2 节评测。
- `balanced`：音色、调性、速度等权。
- `dance`：提高 tempo 权重。

`--seed best` 会遍历所有 seed，选路径代价最低者；论文原算法本身从“给定 seed”开始，因此严格对照实验应使用固定整数 seed。

## 双向“朦胧 → 清晰”滤波过渡

当前版本默认使用一对方向相反的低通滤波扫频：

- **旧曲（Track 1）**：`16000 → 900 Hz`，逐渐变暗、变远、变朦胧；
- **新曲（Track 2）**：`700 → 16000 Hz`，开始时朦胧，随后逐渐恢复完整高频和清晰度。

新曲刚进入时，beat warping、拼接边界以及瞬态不一致最容易被听见。让它先以低通状态进入，再随着音量上升逐渐打开频谱，可以把这些瑕疵隐藏在较暗的声音中。两个滤波器只作用于重叠过渡区，不改变过渡区之外的原曲。

默认命令已经同时启用两个方向的效果：

```bash
autodj-repro transition "1.flac" "2.flac" \
  --beat-backend beat_this \
  --output transition.wav
```

推荐的“遮瑕更强”设置：

```bash
autodj-repro transition "1.flac" "2.flac" \
  --beat-backend beat_this \
  --blur-end-hz 700 \
  --blur-curve 0.60 \
  --reveal-start-hz 450 \
  --reveal-curve 1.45 \
  --reveal-order 3 \
  --output transition_masked.wav
```

较自然、较轻柔的设置：

```bash
autodj-repro transition "1.flac" "2.flac" \
  --beat-backend beat_this \
  --blur-end-hz 1500 \
  --blur-curve 0.90 \
  --blur-order 1 \
  --reveal-start-hz 1400 \
  --reveal-curve 0.90 \
  --reveal-order 1 \
  --output transition_soft.wav
```

参数含义：

- `--reveal-start-hz` 越低，新曲刚进入时越闷，越能掩盖接缝；
- `--reveal-curve` 大于 1 时，新曲保持朦胧的时间更长，后半段才明显变清晰；小于 1 时会更早打开；
- `--reveal-order` 越大，开始阶段对高频的抑制越强；
- `--reveal-end-hz` 控制过渡结束时恢复到多清晰，默认 16 kHz；
- `--no-incoming-reveal` 只关闭新曲的反向效果；
- `--no-outgoing-blur` 只关闭旧曲的朦胧效果。

恢复普通等功率 crossfade：

```bash
autodj-repro transition "1.flac" "2.flac" \
  --beat-backend beat_this \
  --no-outgoing-blur \
  --no-incoming-reveal \
  --output transition_plain.wav
```

输出 JSON 会记录 `incoming_reveal`、`reveal_start_hz`、`reveal_end_hz`、`reveal_curve` 和 `reveal_order`，便于复现实验参数。

## 2. 选择并渲染一对曲目的过渡

```bash
autodj-repro transition track_a.mp3 track_b.mp3 \
  --beat-backend beat_this \
  --beats auto \
  --output transition.wav \
  --cost-plot transition_cost.png \
  --cost-npz transition_costs.npz
```

输出 JSON 会给出 Beat This! 计算的两首歌 BPM、meter、自动选择的 bars/beats、过渡起止秒数、候选数、论文代价和自动长度目标函数。

可以分别调节六类权重：

```bash
autodj-repro transition a.mp3 b.mp3 --beats auto --output mix.wav \
  --w-timbre 1.0 --w-chroma 1.0 --w-loudness 0.5 \
  --w-vocalness 1.5 --w-drop 1.0 --w-section 1.0
```

## Python API 示例

```python
from autodj_repro import (
    analyze_playlist_for_sequencing,
    build_playlist_feature_matrix,
    order_playlist,
    analyze_track_for_transition,
    select_transition_points,
    render_transition,
)

paths = ["a.mp3", "b.mp3", "c.mp3"]
tracks = analyze_playlist_for_sequencing(paths)
X = build_playlist_feature_matrix(
    tracks,
    timbre_weight=1.0,
    key_weight=0.0,
    tempo_weight=0.0,
)
sequence = order_playlist(X, method="ham2", seed=0)
ordered_paths = [paths[i] for i in sequence.order]

from autodj_repro import make_beat_tracker, select_transition_points_auto

tracker = make_beat_tracker("beat_this", checkpoint_path="final0", device="auto")
track1 = analyze_track_for_transition(ordered_paths[0], beat_tracker=tracker)
track2 = analyze_track_for_transition(ordered_paths[1], beat_tracker=tracker)
selection = select_transition_points_auto(track1, track2, target_seconds=16.0)
render_transition(track1, track2, selection, "pair_transition.wav")
```

## 使用真实 scrub 数据

如果有时间序列 `scrub_ratio` 和对应秒数 `scrub_times`：

```python
analysis = analyze_track_for_transition(
    "track.wav",
    scrub_ratio=scrub_ratio,
    scrub_times=scrub_times,
)
```

实现会：归一化 scrub ratio -> median filter 自适应阈值 -> detection function -> peak picking -> 移除前 15 秒峰值 -> 吸附到峰值之前最近的 downbeat。

## 测试

```bash
pytest -q
python examples/demo_synthetic.py
```

## 复现实验建议

1. 固定音频解码器、采样率、Beat This! 模型名和版本；严格实验请显式使用 `--beat-backend beat_this`，避免自动回退。
2. 保存每首曲目的 beat/downbeat/section/drop 中间结果，人工检查 tracking 错误。
3. 排序实验分别报告 HAM-1、HAM-2 的路径总成本，并使用盲听评测“突兀相邻对”。
4. 过渡实验限制两首歌 BPM 差不超过 5，与论文第 4.3 节一致。
5. 用专业标注或预训练模型替换 vocalness 代理。
6. 如果能获得论文使用的 8 维 embedding、Echo Nest 分析结果和 scrub 数据，可直接替换开放代理，从而更接近原始系统。
