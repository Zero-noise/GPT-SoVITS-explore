"""
批量推理示例
演示如何批量处理多个文本
"""

import sys
import os
import json
from pathlib import Path

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.TTS import TTS, TTS_Config
import soundfile as sf
import numpy as np


def batch_inference(
    texts,
    ref_audio_path,
    output_dir="outputs",
    config_path="configs/inference_config.yaml"
):
    """
    批量推理

    Args:
        texts: 文本列表 [(text, text_lang), ...]
        ref_audio_path: 参考音频路径
        output_dir: 输出目录
        config_path: 配置文件路径
    """

    # 创建输出目录
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # 初始化 TTS
    print("🔧 初始化 TTS 引擎...")
    config = TTS_Config(config_path)
    tts = TTS(config)

    print(f"\n📦 开始批量推理，共 {len(texts)} 条\n")

    results = []

    for idx, (text, text_lang) in enumerate(texts, 1):
        print(f"[{idx}/{len(texts)}] 处理: {text[:50]}...")

        try:
            # 推理
            generator = tts.run(
                text=text,
                text_lang=text_lang,
                ref_audio_path=ref_audio_path,
                prompt_lang=text_lang,
                top_k=5,
                temperature=1.0
            )

            # 收集音频
            audio_chunks = []
            sample_rate = None

            for sr, audio_data in generator:
                audio_chunks.append(audio_data)
                sample_rate = sr

            # 保存
            if audio_chunks:
                full_audio = np.concatenate(audio_chunks, axis=0)
                output_path = os.path.join(output_dir, f"output_{idx:03d}.wav")
                sf.write(output_path, full_audio, sample_rate)

                results.append({
                    "index": idx,
                    "text": text,
                    "output": output_path,
                    "duration": len(full_audio) / sample_rate,
                    "status": "success"
                })

                print(f"  ✅ 完成 ({len(full_audio) / sample_rate:.2f}s)")
            else:
                results.append({
                    "index": idx,
                    "text": text,
                    "status": "failed",
                    "error": "未生成音频"
                })
                print(f"  ❌ 失败")

        except Exception as e:
            results.append({
                "index": idx,
                "text": text,
                "status": "failed",
                "error": str(e)
            })
            print(f"  ❌ 错误: {e}")

    # 保存结果
    result_file = os.path.join(output_dir, "batch_results.json")
    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # 统计
    success_count = sum(1 for r in results if r["status"] == "success")
    print(f"\n📊 批量推理完成:")
    print(f"   成功: {success_count}/{len(texts)}")
    print(f"   结果保存至: {result_file}")

    return results


def main():
    """示例用法"""

    # 准备批量文本
    texts = [
        ("你好，这是第一条测试文本。", "zh"),
        ("欢迎使用GPT-SoVITS推理模块。", "zh"),
        ("这个模块专为生产环境设计。", "zh"),
        ("支持多语言和批量处理。", "zh"),
        ("Hello, this is a test.", "en"),
    ]

    # 执行批量推理
    batch_inference(
        texts=texts,
        ref_audio_path="path/to/reference.wav",  # 替换为实际路径
        output_dir="batch_outputs"
    )


if __name__ == "__main__":
    main()
