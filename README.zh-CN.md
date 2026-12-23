# Drum — 上传歌曲，生成鼓谱

[English](README.md) | **简体中文**

上传一首歌 → 分离出鼓声 → 识别每一下鼓点 → 对齐到节拍网格 → 按难度简化 → 五线谱 (MusicXML) / MIDI。

## 运行

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install --no-deps demucs==4.0.1

# 网页版
.venv\Scripts\python -m uvicorn app.server:app --port 8000
# 打开 http://localhost:8000

# 命令行
.venv\Scripts\python -m drumscribe 歌.mp3 -o out --bpm 120
```

第一次分离会自动下载 Demucs 模型 (~80MB)。支持 wav / mp3 / flac / ogg (m4a 需要先转码)。

## 流程

| 阶段 | 文件 | 做法 |
|---|---|---|
| 分离鼓声 | [drumscribe/separate.py](drumscribe/separate.py) | Demucs `htdemucs` 取 drums 音轨；没装 Demucs 时退回 librosa HPSS (效果差很多) |
| 识别鼓点 | [drumscribe/transcribe.py](drumscribe/transcribe.py) | 多频段谱通量找起音点 → 按各频段能量增量用规则分类：底鼓 / 军鼓 / 踩镲 / 吊镲 / 三个通鼓 |
| 节拍 | [drumscribe/rhythm.py](drumscribe/rhythm.py) | librosa 节拍跟踪 → 用"1拍底鼓、2/4拍军鼓"的先验找小节线 → 按每拍实际时长量化到 16 分音符网格；补回被军鼓盖住的踩镲 |
| 难度 | [drumscribe/simplify.py](drumscribe/simplify.py) | 见下表 |
| 导出 | [drumscribe/export.py](drumscribe/export.py) | MusicXML 标准鼓谱记法 (手在上声部、脚在下声部)；GM 第 10 通道 MIDI |

### 难度规则

| 难度 | 规则 |
|---|---|
| 专家 | 全部识别结果 |
| 困难 | 去掉鬼音 (很轻的军鼓)，开镲改为闭镲 |
| 中等 | 对齐到 8 分音符：16 分踩镲减半，切分的重拍底鼓/军鼓挪到前一个 8 分位，通鼓合并为两个，吊镲只留在拍上 |
| 简单 | 只在四分音符拍点上：踩镲每拍一下，底鼓/军鼓只保留拍上的，加花改成军鼓，吊镲只在小节第一拍 |

所有难度都保证同一时刻最多两只手 (按 吊镲 > 军鼓 > 通鼓 > 踩镲 的优先级取舍)。

## 现状与局限

- 识别是信号处理 + 手调规则，**没有训练模型**。测试 ([tests/](tests/)) 用合成鼓声：鼓点基本全对；真实录音会差不少，尤其是通鼓、开镲/叮叮镲 (ride，目前会被当成踩镲)。准确度的大头升级是把 `detect_hits` 换成训练好的鼓谱转写 (ADT) 模型，接口只需返回 `list[Hit]`。
- 只支持 4/4 拍和 16 分音符网格；三连音、shuffle 会被硬量化。
- 速度识别可能差一倍 (把 140 认成 70)；知道速度时填上 BPM 能解决。
- 网页播放用的是浏览器合成的鼓声，可以和分离出的鼓声同时播放来对比。

## 测试

```powershell
.venv\Scripts\python -m pytest -q
```
