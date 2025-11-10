# GPT-SoVITS 推理模块部署指南

本文档介绍如何在生产环境中部署 GPT-SoVITS 推理模块。

## 📋 部署前准备

### 系统要求

- **操作系统**：Linux (推荐 Ubuntu 20.04+)、Windows 10+、macOS
- **Python**: 3.8 - 3.11
- **显卡**（推荐）：NVIDIA GPU with CUDA 11.8+ (显存 ≥ 6GB)
- **内存**：≥ 16GB RAM
- **存储**：≥ 10GB 可用空间

### 必需文件

1. **预训练模型**
   - GPT 模型 (.ckpt)
   - SoVITS 模型 (.pth)
   - BERT 模型
   - HuBERT 模型
   - 说话人验证模型

2. **配置文件**
   - `configs/inference_config.yaml`

## 🚀 部署步骤

### 1. 环境准备

#### 方式 A: 使用 virtualenv

```bash
# 创建虚拟环境
python3 -m venv venv

# 激活虚拟环境
source venv/bin/activate  # Linux/macOS
# 或
venv\Scripts\activate  # Windows
```

#### 方式 B: 使用 conda

```bash
# 创建 conda 环境
conda create -n gpt-sovits-inference python=3.10 -y
conda activate gpt-sovits-inference
```

### 2. 安装依赖

#### GPU 版本（推荐）

```bash
# 安装 PyTorch (CUDA 11.8)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 或 CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 安装其他依赖
pip install -r requirements.txt
```

#### CPU 版本

```bash
# 安装 PyTorch (CPU)
pip install torch torchvision torchaudio

# 安装其他依赖
pip install -r requirements.txt
```

### 3. 下载模型

```bash
# 创建模型目录
mkdir -p pretrained_models

# 下载模型（根据实际情况调整）
# 方式 1: 从 Hugging Face 下载
# 方式 2: 从 ModelScope 下载
# 方式 3: 使用已训练的模型

# 确保目录结构如下：
pretrained_models/
├── gpt_weights.ckpt
├── sovits_weights.pth
├── chinese-roberta-wwm-ext-large/
├── chinese-hubert-base/
└── speech_campplus_sv_zh-cn_16k-common.pt
```

### 4. 配置服务

编辑 `configs/inference_config.yaml`：

```yaml
# 模型路径
t2s_weights_path: "pretrained_models/gpt_weights.ckpt"
vits_weights_path: "pretrained_models/sovits_weights.pth"
bert_base_path: "pretrained_models/chinese-roberta-wwm-ext-large"
cnhubert_base_path: "pretrained_models/chinese-hubert-base"

# 设备配置
device: "cuda"  # GPU
# device: "cpu"  # CPU

is_half: true  # GPU 上启用 FP16
gpu_id: "0"    # GPU ID
```

### 5. 测试安装

```bash
# 测试基础推理
python examples/basic_inference.py

# 启动 API 服务（测试模式）
python api/inference_api.py -a 127.0.0.1 -p 9880
```

访问 `http://localhost:9880/health` 检查服务状态。

## 🏭 生产部署

### 方式 1: Systemd 服务（Linux）

1. 创建服务文件：

```bash
sudo nano /etc/systemd/system/gpt-sovits-inference.service
```

2. 添加以下内容：

```ini
[Unit]
Description=GPT-SoVITS Inference API
After=network.target

[Service]
Type=simple
User=your_user
WorkingDirectory=/path/to/GPT_SoVITS_Inference
Environment="PATH=/path/to/venv/bin"
ExecStart=/path/to/venv/bin/python api/inference_api.py -a 0.0.0.0 -p 9880 -c configs/inference_config.yaml
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

3. 启动服务：

```bash
sudo systemctl daemon-reload
sudo systemctl enable gpt-sovits-inference
sudo systemctl start gpt-sovits-inference
sudo systemctl status gpt-sovits-inference
```

### 方式 2: Docker 部署

1. 创建 Dockerfile：

```dockerfile
FROM python:3.10-slim

WORKDIR /app

# 安装系统依赖
RUN apt-get update && apt-get install -y \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# 复制文件
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# 暴露端口
EXPOSE 9880

# 启动服务
CMD ["python", "api/inference_api.py", "-a", "0.0.0.0", "-p", "9880"]
```

2. 构建镜像：

```bash
docker build -t gpt-sovits-inference:latest .
```

3. 运行容器：

```bash
docker run -d \
  --name gpt-sovits-inference \
  --gpus all \
  -p 9880:9880 \
  -v $(pwd)/pretrained_models:/app/pretrained_models \
  -v $(pwd)/configs:/app/configs \
  gpt-sovits-inference:latest
```

### 方式 3: Nginx 反向代理

```nginx
upstream gpt_sovits {
    server 127.0.0.1:9880;
}

server {
    listen 80;
    server_name your-domain.com;

    client_max_body_size 50M;

    location / {
        proxy_pass http://gpt_sovits;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;

        # 超时设置（推理可能需要较长时间）
        proxy_connect_timeout 300;
        proxy_send_timeout 300;
        proxy_read_timeout 300;
    }
}
```

## 📊 性能优化

### GPU 优化

```yaml
# inference_config.yaml
device: "cuda"
is_half: true  # 启用 FP16，提速 1.5-2x
```

### 批量处理

```python
# 使用批量推理提高吞吐量
{
    "batch_size": 5,
    "parallel_infer": True
}
```

### 模型量化（可选）

```python
# 转换为 ONNX 格式（更快的推理）
# 或使用 TorchScript
```

## 🔒 安全建议

### 1. API 认证

添加 API Key 验证：

```python
# api/inference_api.py
from fastapi import Header, HTTPException

async def verify_api_key(x_api_key: str = Header(...)):
    if x_api_key != "your-secret-key":
        raise HTTPException(status_code=403, detail="Invalid API Key")

@app.post("/tts", dependencies=[Depends(verify_api_key)])
async def tts_inference(request: TTSRequest):
    ...
```

### 2. 速率限制

```python
from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)

@app.post("/tts")
@limiter.limit("10/minute")
async def tts_inference(request: TTSRequest):
    ...
```

### 3. HTTPS

使用 Let's Encrypt 配置 SSL：

```bash
sudo certbot --nginx -d your-domain.com
```

## 📈 监控和日志

### 日志配置

```python
# 在 api/inference_api.py 中
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('inference.log'),
        logging.StreamHandler()
    ]
)
```

### 健康检查

```bash
# 使用 cron 定期检查
*/5 * * * * curl -f http://localhost:9880/health || systemctl restart gpt-sovits-inference
```

### Prometheus 监控（可选）

```python
from prometheus_fastapi_instrumentator import Instrumentator

app = FastAPI()
Instrumentator().instrument(app).expose(app)
```

## 🐛 故障排查

### 常见问题

**1. 服务无法启动**
```bash
# 检查日志
sudo journalctl -u gpt-sovits-inference -f

# 检查端口占用
sudo lsof -i :9880
```

**2. GPU 内存不足**
```yaml
# 修改配置
is_half: true
batch_size: 1
```

**3. 推理速度慢**
```bash
# 检查 GPU 使用情况
nvidia-smi

# 启用 CUDA
device: "cuda"
is_half: true
```

**4. 模块导入错误**
```bash
# 设置 PYTHONPATH
export PYTHONPATH=/path/to/GPT_SoVITS_Inference:$PYTHONPATH
```

## 📞 技术支持

如遇到部署问题：

1. 检查系统日志
2. 查看错误堆栈
3. 验证模型文件完整性
4. 确认依赖版本兼容性

## 📚 相关资源

- [README.md](README.md) - 使用文档
- [examples/](examples/) - 代码示例
- [原项目](https://github.com/RVC-Boss/GPT-SoVITS) - GPT-SoVITS 完整版

---

**部署完成后**，你应该能够通过 HTTP API 调用推理服务，享受高性能的语音合成能力！
