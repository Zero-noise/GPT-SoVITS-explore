"""
GPT-SoVITS 推理专用 API 服务

用法:
    python GPT_SoVITS_Inference/api/inference_api.py -a 127.0.0.1 -p 9880 -c configs/inference_config.yaml

参数:
    -a, --bind_addr: 绑定地址 (默认: 127.0.0.1)
    -p, --port: 绑定端口 (默认: 9880)
    -c, --config: 推理配置文件路径

API 端点:
    POST /tts - TTS 推理
    POST /set_gpt_weights - 切换 GPT 模型
    POST /set_sovits_weights - 切换 SoVITS 模型
    GET /health - 健康检查
"""

import os
import sys

# 添加父目录到 Python 路径
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(os.path.dirname(current_dir))
sys.path.insert(0, parent_dir)
sys.path.insert(0, os.path.join(parent_dir, "GPT_SoVITS_Inference"))

import argparse
import subprocess
import traceback
from typing import Generator
from io import BytesIO

import numpy as np
import soundfile as sf
from fastapi import FastAPI, Response, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
import uvicorn
from pydantic import BaseModel

from core.TTS import TTS, TTS_Config


# ==================== 请求模型 ====================

class TTSRequest(BaseModel):
    """TTS 推理请求参数"""
    text: str
    text_lang: str
    ref_audio_path: str
    aux_ref_audio_paths: list = None
    prompt_lang: str
    prompt_text: str = ""
    top_k: int = 5
    top_p: float = 1.0
    temperature: float = 1.0
    text_split_method: str = "cut5"
    batch_size: int = 1
    batch_threshold: float = 0.75
    split_bucket: bool = True
    speed_factor: float = 1.0
    seed: int = -1
    media_type: str = "wav"
    streaming_mode: bool = False
    parallel_infer: bool = True
    repetition_penalty: float = 1.35
    sample_steps: int = 32
    super_sampling: bool = False


class ModelWeightsRequest(BaseModel):
    """模型权重切换请求"""
    weights_path: str


# ==================== 音频打包函数 ====================

def pack_wav(io_buffer: BytesIO, data: np.ndarray, rate: int):
    """打包为 WAV 格式"""
    io_buffer = BytesIO()
    sf.write(io_buffer, data, rate, format="wav")
    return io_buffer


def pack_ogg(io_buffer: BytesIO, data: np.ndarray, rate: int):
    """打包为 OGG 格式"""
    with sf.SoundFile(io_buffer, mode="w", samplerate=rate, channels=1, format="ogg") as audio_file:
        audio_file.write(data)
    return io_buffer


def pack_aac(io_buffer: BytesIO, data: np.ndarray, rate: int):
    """打包为 AAC 格式（需要 ffmpeg）"""
    process = subprocess.Popen(
        [
            "ffmpeg",
            "-f", "s16le",
            "-ar", str(rate),
            "-ac", "1",
            "-i", "pipe:0",
            "-c:a", "aac",
            "-b:a", "192k",
            "-vn",
            "-f", "adts",
            "pipe:1",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    out, _ = process.communicate(input=data.tobytes())
    io_buffer.write(out)
    return io_buffer


# ==================== API 应用初始化 ====================

def create_app(config_path: str):
    """创建 FastAPI 应用"""

    # 初始化 TTS 引擎
    tts_config = TTS_Config(config_path)
    tts_pipeline = TTS(tts_config)

    app = FastAPI(
        title="GPT-SoVITS 推理 API",
        description="语音合成推理服务",
        version="1.0.0"
    )

    # ==================== API 端点 ====================

    @app.get("/")
    async def root():
        """根路径"""
        return {
            "message": "GPT-SoVITS 推理 API",
            "version": "1.0.0",
            "endpoints": ["/tts", "/set_gpt_weights", "/set_sovits_weights", "/health"]
        }

    @app.get("/health")
    async def health_check():
        """健康检查"""
        return {
            "status": "healthy",
            "gpt_model": tts_config.t2s_weights_path if hasattr(tts_config, 't2s_weights_path') else None,
            "sovits_model": tts_config.vits_weights_path if hasattr(tts_config, 'vits_weights_path') else None
        }

    @app.post("/tts")
    async def tts_inference(request: TTSRequest):
        """
        TTS 推理端点

        返回音频流或错误信息
        """
        try:
            # 准备推理参数
            gen = tts_pipeline.run(
                text=request.text,
                text_lang=request.text_lang,
                ref_audio_path=request.ref_audio_path,
                aux_ref_audio_paths=request.aux_ref_audio_paths,
                prompt_text=request.prompt_text,
                prompt_lang=request.prompt_lang,
                top_k=request.top_k,
                top_p=request.top_p,
                temperature=request.temperature,
                text_split_method=request.text_split_method,
                batch_size=request.batch_size,
                batch_threshold=request.batch_threshold,
                split_bucket=request.split_bucket,
                speed_factor=request.speed_factor,
                seed=request.seed,
                parallel_infer=request.parallel_infer,
                repetition_penalty=request.repetition_penalty,
                sample_steps=request.sample_steps,
                super_sampling=request.super_sampling
            )

            # 流式模式
            if request.streaming_mode:
                def generate_audio():
                    for sr, audio_data in gen:
                        io_buffer = BytesIO()
                        if request.media_type == "ogg":
                            pack_ogg(io_buffer, audio_data, sr)
                        elif request.media_type == "aac":
                            pack_aac(io_buffer, audio_data, sr)
                        else:  # wav
                            pack_wav(io_buffer, audio_data, sr)

                        io_buffer.seek(0)
                        yield io_buffer.read()

                return StreamingResponse(
                    generate_audio(),
                    media_type=f"audio/{request.media_type}"
                )

            # 非流式模式：收集所有音频
            else:
                audio_chunks = []
                sample_rate = None

                for sr, audio_data in gen:
                    audio_chunks.append(audio_data)
                    sample_rate = sr

                if not audio_chunks:
                    raise HTTPException(status_code=400, detail="生成音频失败")

                # 合并音频
                full_audio = np.concatenate(audio_chunks, axis=0)

                # 打包音频
                io_buffer = BytesIO()
                if request.media_type == "ogg":
                    pack_ogg(io_buffer, full_audio, sample_rate)
                elif request.media_type == "aac":
                    pack_aac(io_buffer, full_audio, sample_rate)
                else:  # wav
                    pack_wav(io_buffer, full_audio, sample_rate)

                io_buffer.seek(0)

                return Response(
                    content=io_buffer.read(),
                    media_type=f"audio/{request.media_type}"
                )

        except Exception as e:
            traceback.print_exc()
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/set_gpt_weights")
    async def set_gpt_weights(request: ModelWeightsRequest):
        """切换 GPT 模型权重"""
        try:
            if not os.path.exists(request.weights_path):
                raise HTTPException(status_code=400, detail=f"模型文件不存在: {request.weights_path}")

            tts_pipeline.set_gpt_weights(request.weights_path)
            return {"status": "success", "weights_path": request.weights_path}

        except Exception as e:
            traceback.print_exc()
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/set_sovits_weights")
    async def set_sovits_weights(request: ModelWeightsRequest):
        """切换 SoVITS 模型权重"""
        try:
            if not os.path.exists(request.weights_path):
                raise HTTPException(status_code=400, detail=f"模型文件不存在: {request.weights_path}")

            tts_pipeline.set_sovits_weights(request.weights_path)
            return {"status": "success", "weights_path": request.weights_path}

        except Exception as e:
            traceback.print_exc()
            raise HTTPException(status_code=400, detail=str(e))

    return app


# ==================== 主函数 ====================

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="GPT-SoVITS 推理 API 服务")
    parser.add_argument("-c", "--config", type=str,
                        default="configs/inference_config.yaml",
                        help="推理配置文件路径")
    parser.add_argument("-a", "--bind_addr", type=str,
                        default="127.0.0.1",
                        help="绑定地址")
    parser.add_argument("-p", "--port", type=int,
                        default=9880,
                        help="绑定端口")

    args = parser.parse_args()

    # 创建应用
    app = create_app(args.config)

    # 启动服务
    print(f"🚀 启动 GPT-SoVITS 推理 API 服务...")
    print(f"📍 地址: http://{args.bind_addr}:{args.port}")
    print(f"📄 配置: {args.config}")
    print(f"📖 文档: http://{args.bind_addr}:{args.port}/docs")

    uvicorn.run(
        app,
        host=args.bind_addr,
        port=args.port,
        log_level="info"
    )


if __name__ == "__main__":
    main()
