"""
API 客户端示例
演示如何通过 HTTP API 调用推理服务
"""

import requests
import json


class TTSClient:
    """TTS API 客户端"""

    def __init__(self, base_url="http://localhost:9880"):
        self.base_url = base_url

    def health_check(self):
        """健康检查"""
        response = requests.get(f"{self.base_url}/health")
        return response.json()

    def tts(
        self,
        text,
        text_lang,
        ref_audio_path,
        prompt_text="",
        prompt_lang="zh",
        top_k=5,
        temperature=1.0,
        media_type="wav",
        output_file="output.wav",
        **kwargs
    ):
        """
        调用 TTS 推理

        Args:
            text: 要合成的文本
            text_lang: 文本语言 (zh/en/ja/ko/yue)
            ref_audio_path: 参考音频路径
            prompt_text: 参考音频的文本
            prompt_lang: 参考音频的语言
            top_k: Top-K 采样
            temperature: 温度参数
            media_type: 输出格式 (wav/ogg/aac)
            output_file: 输出文件路径
            **kwargs: 其他参数
        """

        # 准备请求数据
        data = {
            "text": text,
            "text_lang": text_lang,
            "ref_audio_path": ref_audio_path,
            "prompt_text": prompt_text,
            "prompt_lang": prompt_lang,
            "top_k": top_k,
            "temperature": temperature,
            "media_type": media_type,
            **kwargs
        }

        # 发送请求
        print(f"📡 发送请求到: {self.base_url}/tts")
        print(f"📄 文本: {text}")

        response = requests.post(
            f"{self.base_url}/tts",
            json=data,
            stream=kwargs.get("streaming_mode", False)
        )

        # 处理响应
        if response.status_code == 200:
            # 保存音频
            with open(output_file, "wb") as f:
                if kwargs.get("streaming_mode", False):
                    # 流式保存
                    for chunk in response.iter_content(chunk_size=4096):
                        f.write(chunk)
                else:
                    f.write(response.content)

            print(f"✅ 推理成功！音频已保存到: {output_file}")
            return True
        else:
            print(f"❌ 推理失败: {response.status_code}")
            print(response.json())
            return False

    def set_gpt_weights(self, weights_path):
        """切换 GPT 模型"""
        response = requests.post(
            f"{self.base_url}/set_gpt_weights",
            json={"weights_path": weights_path}
        )
        return response.json()

    def set_sovits_weights(self, weights_path):
        """切换 SoVITS 模型"""
        response = requests.post(
            f"{self.base_url}/set_sovits_weights",
            json={"weights_path": weights_path}
        )
        return response.json()


def main():
    """示例用法"""

    print("🚀 GPT-SoVITS API 客户端示例\n")

    # 创建客户端
    client = TTSClient(base_url="http://localhost:9880")

    # 1. 健康检查
    print("🏥 健康检查...")
    try:
        health = client.health_check()
        print(f"   状态: {health.get('status')}")
        print(f"   GPT 模型: {health.get('gpt_model')}")
        print(f"   SoVITS 模型: {health.get('sovits_model')}\n")
    except Exception as e:
        print(f"   ❌ 无法连接到服务器: {e}\n")
        return

    # 2. 基础推理
    print("⚙️  执行推理...")
    success = client.tts(
        text="你好，欢迎使用GPT-SoVITS推理API！",
        text_lang="zh",
        ref_audio_path="path/to/reference.wav",  # 替换为实际路径
        prompt_text="参考音频的文本",
        prompt_lang="zh",
        output_file="api_output.wav"
    )

    if success:
        print("\n✅ 所有测试完成！")
    else:
        print("\n❌ 测试失败")


def example_advanced():
    """高级用法示例"""

    client = TTSClient()

    # 流式推理
    print("🌊 流式推理示例...")
    client.tts(
        text="这是一段很长的文本" * 10,
        text_lang="zh",
        ref_audio_path="reference.wav",
        prompt_lang="zh",
        streaming_mode=True,  # 启用流式
        output_file="streaming_output.wav"
    )

    # 批量处理
    print("\n📦 批量处理示例...")
    client.tts(
        text="长文本" * 100,
        text_lang="zh",
        ref_audio_path="reference.wav",
        prompt_lang="zh",
        batch_size=5,  # 批量处理
        parallel_infer=True,  # 并行推理
        output_file="batch_output.wav"
    )

    # 调整参数
    print("\n🎛️  参数调整示例...")
    client.tts(
        text="调整后的语音合成",
        text_lang="zh",
        ref_audio_path="reference.wav",
        prompt_lang="zh",
        top_k=3,  # 更确定的输出
        temperature=0.8,  # 降低随机性
        speed_factor=1.2,  # 加快语速
        sample_steps=64,  # 提高质量（v3/v4）
        output_file="tuned_output.wav"
    )


if __name__ == "__main__":
    # 运行基础示例
    main()

    # 取消注释以运行高级示例
    # example_advanced()
