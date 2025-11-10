"""
基础推理示例
演示如何使用 TTS 类进行语音合成
"""

import sys
import os

# 添加模块路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.TTS import TTS, TTS_Config
import soundfile as sf


def main():
    """基础推理示例"""

    print("🚀 GPT-SoVITS 推理示例\n")

    # 1. 加载配置
    print("📝 加载配置文件...")
    config_path = "configs/inference_config.yaml"
    config = TTS_Config(config_path)

    # 2. 初始化 TTS 引擎
    print("🔧 初始化 TTS 引擎...")
    tts = TTS(config)

    # 3. 准备推理参数
    text = "你好，这是一个GPT-SoVITS推理示例。"
    text_lang = "zh"
    ref_audio_path = "path/to/reference.wav"  # 替换为实际路径
    prompt_text = "参考音频的文本内容"
    prompt_lang = "zh"

    print(f"\n📄 文本: {text}")
    print(f"🎤 参考音频: {ref_audio_path}")

    # 4. 执行推理
    print("\n⚙️  开始推理...")
    try:
        generator = tts.run(
            text=text,
            text_lang=text_lang,
            ref_audio_path=ref_audio_path,
            prompt_text=prompt_text,
            prompt_lang=prompt_lang,
            top_k=5,
            top_p=1.0,
            temperature=1.0,
            text_split_method="cut5",
            batch_size=1,
            speed_factor=1.0,
            seed=-1,
            parallel_infer=True,
            repetition_penalty=1.35
        )

        # 5. 保存音频
        output_path = "output.wav"
        print(f"💾 保存音频到: {output_path}")

        audio_chunks = []
        sample_rate = None

        for sr, audio_data in generator:
            audio_chunks.append(audio_data)
            sample_rate = sr
            print(f"  生成音频片段: {len(audio_data)} 采样点")

        # 合并并保存
        if audio_chunks:
            import numpy as np
            full_audio = np.concatenate(audio_chunks, axis=0)
            sf.write(output_path, full_audio, sample_rate)
            print(f"\n✅ 推理完成！音频已保存到: {output_path}")
            print(f"   采样率: {sample_rate} Hz")
            print(f"   时长: {len(full_audio) / sample_rate:.2f} 秒")
        else:
            print("\n❌ 推理失败：未生成音频")

    except Exception as e:
        print(f"\n❌ 推理出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
