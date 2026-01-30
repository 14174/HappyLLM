"""
SFT 数据下载和处理脚本
下载 BelleGroup/train_3.5M_CN 数据集并转换为对话格式
"""
import os
import json
import subprocess
from pathlib import Path
from tqdm import tqdm

BASE_DIR = Path("/lpai/volumes/ss-sai-bd-ga/jibingyu/practice/happy_llm/data").resolve()
SFT_DIR = BASE_DIR / "sft"

SFT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("SFT 数据下载和处理")
print("=" * 60)

# 1) 下载 SFT 数据集（到 SFT_DIR/BelleGroup）
print("\n[1/2] 下载 SFT 数据集...")
try:
    subprocess.run(
        [
            "huggingface-cli", "download",
            "--repo-type", "dataset",
            "--resume-download",
            "BelleGroup/train_3.5M_CN",
            "--local-dir", str(SFT_DIR / "BelleGroup"),
            "--local-dir-use-symlinks", "False",
        ],
        check=True
    )
    print("✓ SFT 数据下载完成")
except subprocess.CalledProcessError as e:
    print(f"下载失败: {e}")
    print("请手动下载或检查 huggingface-cli 配置")
    print("手动下载链接: https://huggingface.co/datasets/BelleGroup/train_3.5M_CN")
    exit(1)

print("\n[2/2] 处理 SFT 数据...")

# 2) 处理 SFT 数据
def convert_message(data):
    """
    将原始数据转换为标准格式
    """
    message = [
        {"role": "system", "content": "你是一个AI助手"},
    ]
    for item in data:
        if item['from'] == 'human':
            message.append({'role': 'user', 'content': item['value']})
        elif item['from'] == 'assistant':
            message.append({'role': 'assistant', 'content': item['value']})
    return message

sft_input = SFT_DIR / 'BelleGroup' / 'train_3.5M_CN.json'
sft_output = BASE_DIR / 'BelleGroup_sft.jsonl'

if sft_input.exists():
    with open(sft_output, 'w', encoding='utf-8') as sft:
        with open(sft_input, 'r', encoding='utf-8') as f:
            data = f.readlines()
            for item in tqdm(data, desc="处理 SFT 数据"):
                try:
                    item_data = json.loads(item)
                    message = convert_message(item_data['conversations'])
                    sft.write(json.dumps(message, ensure_ascii=False) + '\n')
                except Exception as e:
                    print(f"处理行时出错: {e}")
                    continue
    print(f"✓ SFT 数据处理完成: {sft_output}")
else:
    print(f"错误: 找不到文件 {sft_input}")
    print("可能的原因：")
    print("1. 下载未完成")
    print("2. 文件名不匹配")
    print(f"请检查目录: {SFT_DIR / 'BelleGroup'}")
    exit(1)

print("\n" + "=" * 60)
print("SFT 数据处理完成！")
print(f"输出文件: {sft_output}")
print("=" * 60)
