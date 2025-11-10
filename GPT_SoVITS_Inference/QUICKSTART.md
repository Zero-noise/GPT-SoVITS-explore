# 快速开始指南

5 分钟快速上手 GPT-SoVITS 推理模块！

## ⚡ 快速安装

```bash
# 1. 进入目录
cd GPT_SoVITS_Inference

# 2. 安装依赖
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt

# 3. 下载模型（替换为实际下载链接）
# 将模型文件放到 pretrained_models/ 目录
```

## 🚀 三种使用方式

### 方式 1: REST API（推荐用于生产）

```bash
# 启动 API 服务
python api/inference_api.py -a 0.0.0.0 -p 9880

# 另一个终端调用 API
curl -X POST "http://localhost:9880/tts" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "你好，欢迎使用GPT-SoVITS",
    "text_lang": "zh",
    "ref_audio_path": "reference.wav",
    "prompt_lang": "zh"
  }' \
  --output output.wav
```

### 方式 2: Python SDK

```python
import sys
sys.path.append(".")

from core.TTS import TTS, TTS_Config

# 加载配置
config = TTS_Config("configs/inference_config.yaml")
tts = TTS(config)

# 推理
generator = tts.run(
    text="你好世界",
    text_lang="zh",
    ref_audio_path="reference.wav",
    prompt_lang="zh"
)

# 保存音频
import soundfile as sf
import numpy as np

audio_chunks = []
for sr, audio in generator:
    audio_chunks.append(audio)

full_audio = np.concatenate(audio_chunks)
sf.write("output.wav", full_audio, sr)
```

### 方式 3: 使用示例脚本

```bash
# 基础推理
python examples/basic_inference.py

# API 客户端
python examples/api_client.py

# 批量处理
python examples/batch_inference.py
```

## 🎛️ 常用参数

```python
{
    # 必需参数
    "text": "要合成的文本",
    "text_lang": "zh",  # zh/en/ja/ko/yue
    "ref_audio_path": "参考音频路径",
    "prompt_lang": "zh",

    # 可选参数（调优）
    "top_k": 5,           # 1-100, 越小越确定
    "temperature": 1.0,   # 0.1-2.0, 越低越稳定
    "speed_factor": 1.0,  # 0.5-2.0, 语速
    "sample_steps": 32,   # 8-128, v3/v4 质量
}
```

## 📝 配置文件

编辑 `configs/inference_config.yaml`：

```yaml
# 模型路径
t2s_weights_path: "pretrained_models/gpt.ckpt"
vits_weights_path: "pretrained_models/sovits.pth"

# 设备
device: "cuda"  # 或 "cpu"
is_half: true   # GPU 启用 FP16
```

## 🎯 预期效果

- **质量**: 高度相似的音色克隆
- **速度**: GPU 上约 10-20x 实时速度
- **延迟**: 单句 1-3 秒

## ❓ 常见问题

**Q: 如何获得更好的音质？**
```yaml
sample_steps: 64      # 提高采样步数
temperature: 0.8      # 降低随机性
top_k: 3              # 更确定的输出
```

**Q: 如何加快推理速度？**
```yaml
device: "cuda"
is_half: true         # FP16
sample_steps: 16      # 降低采样步数
```

**Q: 如何处理长文本？**
```python
{
    "batch_size": 5,
    "parallel_infer": True,
    "text_split_method": "cut5"
}
```

## 📚 下一步

- 阅读 [README.md](README.md) 了解详细功能
- 查看 [DEPLOYMENT.md](DEPLOYMENT.md) 学习部署
- 浏览 [examples/](examples/) 查看更多示例

---

开始享受语音合成的乐趣吧！🎉
