"""
预训练数据下载和处理脚本
下载 seq-monkey 数据集并进行文本切分处理
"""
import os
import json
import tarfile
from pathlib import Path
from tqdm import tqdm

BASE_DIR = Path("/lpai/volumes/ss-sai-bd-ga/jibingyu/practice/happy_llm/data").resolve()
PRETRAIN_DIR = BASE_DIR / "pretrain"

PRETRAIN_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("预训练数据下载和处理")
print("=" * 60)

# 定义文件路径
archive_path = PRETRAIN_DIR / "mobvoi_seq_monkey_general_open_corpus.jsonl.tar.bz2"
extracted_file = PRETRAIN_DIR / 'mobvoi_seq_monkey_general_open_corpus.jsonl'

# 1) 下载预训练数据（到 PRETRAIN_DIR）
print("\n[1/3] 下载预训练数据...")
if archive_path.exists():
    print(f"✓ 压缩文件已存在，跳过下载: {archive_path}")
else:
    try:
        # 尝试使用 modelscope Python API
        from modelscope.hub.api import HubApi
        api = HubApi()
        api.download_dataset(
            dataset_name='ddzhu123/seq-monkey',
            file_paths=['mobvoi_seq_monkey_general_open_corpus.jsonl.tar.bz2'],
            local_dir=str(PRETRAIN_DIR)
        )
        print("✓ 预训练数据下载完成")
    except ImportError:
        print("错误: modelscope 未安装。请运行: pip install modelscope")
        print("或者手动下载数据到:", PRETRAIN_DIR)
        print("下载链接: https://www.modelscope.cn/datasets/ddzhu123/seq-monkey")
        exit(1)
    except Exception as e:
        print(f"下载失败: {e}")
        print("请手动下载数据到:", PRETRAIN_DIR)
        exit(1)

# 2) 解压预训练数据（解到 PRETRAIN_DIR 下）
print("\n[2/3] 解压预训练数据...")
if extracted_file.exists():
    print(f"✓ 解压文件已存在，跳过解压: {extracted_file}")
elif archive_path.exists():
    try:
        with tarfile.open(archive_path, 'r:bz2') as tar:
            tar.extractall(path=PRETRAIN_DIR)
        print(f"✓ 解压完成: {archive_path}")
    except Exception as e:
        print(f"解压失败: {e}")
        exit(1)
else:
    print(f"错误: 找不到压缩文件 {archive_path}")
    exit(1)

print("\n[3/3] 处理预训练数据...")

# 3) 处理预训练数据
def split_text(text, chunk_size=512):
    """将文本按指定长度切分成块"""
    return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

input_file = PRETRAIN_DIR / 'mobvoi_seq_monkey_general_open_corpus.jsonl'
output_file = BASE_DIR / 'seq_monkey_datawhale.jsonl'

if input_file.exists():
    with open(output_file, 'w', encoding='utf-8') as pretrain:
        with open(input_file, 'r', encoding='utf-8') as f:
            data = f.readlines()
            for line in tqdm(data, desc="处理预训练数据"):
                try:
                    line_data = json.loads(line)
                    text = line_data['text']
                    chunks = split_text(text)
                    for chunk in chunks:
                        pretrain.write(json.dumps({'text': chunk}, ensure_ascii=False) + '\n')
                except Exception as e:
                    print(f"处理行时出错: {e}")
                    continue
    print(f"✓ 预训练数据处理完成: {output_file}")
else:
    print(f"错误: 找不到文件 {input_file}")
    exit(1)

print("\n" + "=" * 60)
print("预训练数据处理完成！")
print(f"输出文件: {output_file}")
print("=" * 60)
