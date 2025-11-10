# GPT-SoVITS 推理模块

> 独立的语音合成推理引擎，专为生产环境设计

## 📖 简介

这是 GPT-SoVITS 的**独立推理模块**，从完整项目中提取并重构，专注于：

- ✅ **纯推理功能**：移除所有训练相关代码
- ✅ **轻量化部署**：减少依赖，降低部署复杂度
- ✅ **生产就绪**：提供 REST API、配置管理、错误处理
- ✅ **易于集成**：清晰的模块结构，便于集成到其他系统

## 🎯 功能特性

- 🎤 **少样本语音克隆**：5秒参考音频即可克隆声音
- 🌍 **多语言支持**：中文、英文、日文、韩文、粤语
- 🚀 **高性能推理**：支持 GPU 加速、半精度推理
- 🔌 **REST API**：完整的 HTTP API 接口
- ⚙️ **灵活配置**：YAML 配置文件管理
- 📦 **批量处理**：支持长文本自动切分和批处理

## 📦 目录结构

```
GPT_SoVITS_Inference/
├── __init__.py              # 模块初始化
├── README.md                # 本文档
├── requirements.txt         # 依赖列表（仅推理）
│
├── api/                     # API 服务
│   └── inference_api.py     # FastAPI 推理服务
│
├── configs/                 # 配置文件
│   └── inference_config.yaml # 推理配置
│
├── core/                    # 核心推理引擎
│   ├── TTS.py              # TTS 推理主类
│   ├── TextPreprocessor.py # 文本预处理
│   └── text_segmentation_method.py # 文本切分
│
├── models/                  # 模型相关
│   ├── AR/                 # GPT 自回归模型
│   ├── BigVGAN/            # 声码器
│   ├── module/             # VITS 模型组件
│   ├── feature_extractor/  # HuBERT 特征提取
│   ├── eres2net/           # 说话人嵌入
│   ├── sv.py               # 说话人验证
│   └── process_ckpt.py     # 模型加载工具
│
├── text/                    # 多语言文本处理
│   ├── chinese.py          # 中文
│   ├── english.py          # 英文
│   ├── japanese.py         # 日文
│   ├── korean.py           # 韩文
│   └── cantonese.py        # 粤语
│
└── tools/                   # 工具模块
    ├── i18n/               # 国际化
    ├── audio_sr.py         # 音频超分辨率
    └── my_utils.py         # 通用工具
```

## 🚀 快速开始

### 1. 安装依赖

```bash
# 克隆项目（或直接使用此目录）
cd GPT_SoVITS_Inference

# 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或 venv\Scripts\activate  # Windows

# 安装 PyTorch（GPU 版本示例，CUDA 11.8）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 安装其他依赖
pip install -r requirements.txt
```

### 2. 下载预训练模型

将预训练模型放置在 `pretrained_models/` 目录下：

```
pretrained_models/
├── gpt_weights.ckpt                    # GPT 模型
├── sovits_weights.pth                  # SoVITS 模型
├── chinese-roberta-wwm-ext-large/      # BERT 模型
├── chinese-hubert-base/                # HuBERT 模型
└── speech_campplus_sv_zh-cn_16k-common.pt  # 说话人验证模型
```

### 3. 配置推理参数

编辑 `configs/inference_config.yaml`：

```yaml
# 模型路径
t2s_weights_path: "pretrained_models/gpt_weights.ckpt"
vits_weights_path: "pretrained_models/sovits_weights.pth"

# 设备配置
device: "cuda"  # 或 "cpu"
is_half: true   # GPU上建议开启FP16
```

### 4. 启动 API 服务

```bash
python api/inference_api.py -a 0.0.0.0 -p 9880 -c configs/inference_config.yaml
```

访问 API 文档：`http://localhost:9880/docs`

## 📡 API 使用

### 推理接口

**POST** `/tts`

```bash
curl -X POST "http://localhost:9880/tts" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "你好，欢迎使用GPT-SoVITS推理模块",
    "text_lang": "zh",
    "ref_audio_path": "reference.wav",
    "prompt_text": "这是参考音频的文本",
    "prompt_lang": "zh",
    "media_type": "wav"
  }' \
  --output output.wav
```

**Python 示例：**

```python
import requests

response = requests.post(
    "http://localhost:9880/tts",
    json={
        "text": "你好，欢迎使用GPT-SoVITS推理模块",
        "text_lang": "zh",
        "ref_audio_path": "reference.wav",
        "prompt_text": "这是参考音频的文本",
        "prompt_lang": "zh",
        "top_k": 5,
        "temperature": 1.0,
        "media_type": "wav"
    }
)

with open("output.wav", "wb") as f:
    f.write(response.content)
```

### 切换模型

```bash
# 切换 GPT 模型
curl -X POST "http://localhost:9880/set_gpt_weights" \
  -H "Content-Type: application/json" \
  -d '{"weights_path": "pretrained_models/new_gpt.ckpt"}'

# 切换 SoVITS 模型
curl -X POST "http://localhost:9880/set_sovits_weights" \
  -H "Content-Type: application/json" \
  -d '{"weights_path": "pretrained_models/new_sovits.pth"}'
```

## 🎛️ 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|-----|------|-------|------|
| `text` | str | **必需** | 要合成的文本 |
| `text_lang` | str | **必需** | 文本语言 (zh/en/ja/ko/yue) |
| `ref_audio_path` | str | **必需** | 参考音频路径 |
| `prompt_text` | str | "" | 参考音频的文本 |
| `prompt_lang` | str | **必需** | 参考音频的语言 |
| `top_k` | int | 5 | Top-K 采样 (1-100) |
| `top_p` | float | 1.0 | Top-P 采样 (0-1) |
| `temperature` | float | 1.0 | 温度参数 (0.1-2.0) |
| `text_split_method` | str | "cut5" | 文本切分方法 |
| `batch_size` | int | 1 | 批处理大小 |
| `speed_factor` | float | 1.0 | 语速 (0.5-2.0) |
| `media_type` | str | "wav" | 输出格式 (wav/ogg/aac) |
| `streaming_mode` | bool | false | 流式输出 |
| `sample_steps` | int | 32 | 采样步数 (v3/v4) |
| `super_sampling` | bool | false | 音频超分辨率 |

## 🔧 Python SDK 使用

```python
import sys
sys.path.append("GPT_SoVITS_Inference")

from core.TTS import TTS, TTS_Config

# 加载配置
config = TTS_Config("configs/inference_config.yaml")

# 初始化 TTS 引擎
tts = TTS(config)

# 推理
generator = tts.run(
    text="你好，欢迎使用GPT-SoVITS",
    text_lang="zh",
    ref_audio_path="reference.wav",
    prompt_text="参考音频文本",
    prompt_lang="zh",
    top_k=5,
    temperature=1.0
)

# 获取音频
for sample_rate, audio_data in generator:
    # 处理音频数据
    import soundfile as sf
    sf.write("output.wav", audio_data, sample_rate)
```

## 📊 性能优化

### GPU 加速

```yaml
# inference_config.yaml
device: "cuda"
is_half: true  # 启用 FP16
```

### 批量处理

```python
# 自动切分长文本并批量处理
response = requests.post(
    "http://localhost:9880/tts",
    json={
        "text": "很长的文本" * 100,
        "batch_size": 5,  # 每批处理5个片段
        "parallel_infer": True,  # 并行推理
        ...
    }
)
```

### 流式输出

```python
# 适用于实时应用
response = requests.post(
    "http://localhost:9880/tts",
    json={
        "text": "...",
        "streaming_mode": True
    },
    stream=True
)

for chunk in response.iter_content(chunk_size=4096):
    # 实时播放音频
    play_audio(chunk)
```

## 🌍 多语言支持

### 支持的语言

- 🇨🇳 中文 (zh)
- 🇬🇧 英文 (en)
- 🇯🇵 日文 (ja)
- 🇰🇷 韩文 (ko)
- 🇭🇰 粤语 (yue)

### 混合语言

```python
# 自动检测和切换语言
{
    "text": "Hello, 你好！こんにちは",
    "text_lang": "auto",  # 自动检测
    ...
}
```

## 🐛 故障排除

### 常见问题

**Q: 导入错误 `ModuleNotFoundError`**

A: 确保正确设置 Python 路径：
```python
import sys
sys.path.append("/path/to/GPT_SoVITS_Inference")
```

**Q: CUDA Out of Memory**

A: 减小 `batch_size` 或启用半精度 `is_half: true`

**Q: 音质不佳**

A:
- 使用高质量的参考音频
- 增加 `sample_steps` (v3/v4模型)
- 调整 `temperature` 和 `top_k`

**Q: 推理速度慢**

A:
- 启用 GPU 和 FP16
- 减少 `sample_steps`
- 使用批量处理

## 📄 许可证

本项目继承自 GPT-SoVITS 项目，遵循相同的许可证。

## 🙏 致谢

- 原项目：[GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS)
- 基于 VITS、GPT、HuBERT 等优秀开源项目

## 📞 支持

如有问题，请提交 Issue 或查阅原项目文档。

---

**注意**：本推理模块仅包含推理功能，如需训练模型，请使用完整的 GPT-SoVITS 项目。
