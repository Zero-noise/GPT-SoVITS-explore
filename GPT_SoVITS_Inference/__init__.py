"""
GPT-SoVITS 推理模块
独立的语音合成推理引擎，不包含训练功能

版本：1.0.0
用途：用于生产环境的纯推理部署
"""

__version__ = "1.0.0"
__author__ = "GPT-SoVITS Team"

from .core.TTS import TTS
from .core.TextPreprocessor import TextPreprocessor

__all__ = ["TTS", "TextPreprocessor"]
