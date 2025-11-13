"""
完整修复数据集中的问题：
1. BOM字符
2. HTML标签导致的长度不匹配
3. 其他不可见字符

运行这个脚本一次，生成干净的数据集
"""
from datasets import load_from_disk
import re

def align_text_and_labels(text, labels, tokenizer):
    """
    对齐文本和标签，确保tokenize后的长度匹配

    策略：
    1. 先清理文本（移除BOM等）
    2. 使用tokenizer编码文本
    3. 根据编码后的实际长度调整标签
    """
    # 步骤1: 清理不可见字符
    original_text = text
    text = text.lstrip('\ufeff\u200b\u200c\u200d')
    text = text.replace('\xa0', ' ').replace('\u3000', ' ')

    # 计算移除了多少前导字符
    removed_prefix = len(original_text) - len(text)

    # 步骤2: tokenize获取实际长度
    try:
        tokens = tokenizer.encode(text, add_special_tokens=False)
        actual_length = len(tokens)
    except Exception as e:
        print(f"  ❌ Tokenize失败: {e}")
        print(f"     文本: {text[:50]}...")
        return text, labels

    # 步骤3: 调整标签长度
    original_label_len = len(labels)

    if len(labels) != actual_length:
        # 情况A: 标签比实际长度多（通常是前面有BOM）
        if len(labels) > actual_length:
            diff = len(labels) - actual_length
            # 优先从前面删除（对应BOM等前导字符）
            if removed_prefix > 0:
                labels = labels[min(diff, removed_prefix):]
            # 如果还有差异，继续从前面删
            if len(labels) > actual_length:
                labels = labels[len(labels) - actual_length:]

        # 情况B: 标签比实际长度少（HTML标签被拆分）
        else:
            diff = actual_length - len(labels)
            # 用O标签填充
            labels = labels + [0] * diff

    return text, labels

def process_example(example, tokenizer, stats):
    """处理单个样本"""
    text = example['data_inputs']
    labels = example['data_labels']

    original_text_len = len(text)
    original_label_len = len(labels)

    # 对齐文本和标签
    cleaned_text, aligned_labels = align_text_and_labels(text, labels, tokenizer)

    # 验证对齐结果
    try:
        tokens = tokenizer.encode(cleaned_text, add_special_tokens=False)
        if len(tokens) != len(aligned_labels):
            stats['failed'] += 1
            stats['failed_samples'].append({
                'text': cleaned_text[:100],
                'token_len': len(tokens),
                'label_len': len(aligned_labels)
            })
        else:
            stats['success'] += 1
            if original_text_len != len(cleaned_text) or original_label_len != len(aligned_labels):
                stats['modified'] += 1
    except Exception as e:
        stats['error'] += 1
        print(f"  ⚠️ 处理异常: {e}")

    return {
        'data_inputs': cleaned_text,
        'data_labels': aligned_labels
    }

def main():
    from transformers import BertTokenizer

    # 路径配置
    original_path = 'ner_data/bilstm_crf_data_aidoc'
    cleaned_path = 'ner_data/bilstm_crf_data_aidoc_cleaned'
    vocab_path = 'ner_data/bilstm_crf_vocab_aidoc.txt'

    print("=" * 60)
    print("数据集清理脚本")
    print("=" * 60)

    # 加载tokenizer
    print(f"\n📚 加载tokenizer: {vocab_path}")
    tokenizer = BertTokenizer(vocab_file=vocab_path)
    print(f"   词表大小: {tokenizer.vocab_size}")

    # 加载数据集
    print(f"\n📂 加载数据集: {original_path}")
    dataset = load_from_disk(original_path)

    print(f"\n数据集划分:")
    for split in dataset.keys():
        print(f"  {split}: {len(dataset[split])} 样本")

    # 处理每个划分
    cleaned_dataset = {}

    for split_name in dataset.keys():
        print(f"\n{'='*60}")
        print(f"处理 {split_name} 集")
        print(f"{'='*60}")

        split_data = dataset[split_name]

        # 统计信息
        stats = {
            'success': 0,
            'modified': 0,
            'failed': 0,
            'error': 0,
            'failed_samples': []
        }

        # 处理数据
        cleaned_split = split_data.map(
            lambda x: process_example(x, tokenizer, stats),
            desc=f"清理 {split_name}"
        )

        cleaned_dataset[split_name] = cleaned_split

        # 打印统计
        print(f"\n📊 处理结果:")
        print(f"   ✓ 成功对齐: {stats['success']} 样本")
        print(f"   ✏️  已修改: {stats['modified']} 样本")
        print(f"   ✗ 对齐失败: {stats['failed']} 样本")
        print(f"   ⚠️  处理异常: {stats['error']} 样本")

        if stats['failed'] > 0:
            print(f"\n❌ 失败样本示例（前3个）:")
            for i, sample in enumerate(stats['failed_samples'][:3]):
                print(f"\n   样本 {i+1}:")
                print(f"     文本: {sample['text']}...")
                print(f"     Token长度: {sample['token_len']}")
                print(f"     标签长度: {sample['label_len']}")

    # 保存清理后的数据集
    print(f"\n{'='*60}")
    print(f"💾 保存清理后的数据集")
    print(f"{'='*60}")
    print(f"目标路径: {cleaned_path}")

    # 重新组装dataset
    from datasets import DatasetDict
    final_dataset = DatasetDict(cleaned_dataset)
    final_dataset.save_to_disk(cleaned_path)

    print(f"\n✅ 数据集清理完成！")
    print(f"\n{'='*60}")
    print(f"使用方法:")
    print(f"{'='*60}")
    print(f"在训练脚本中，修改数据加载路径:")
    print(f"")
    print(f"  # 原来")
    print(f"  # train_data = load_from_disk('{original_path}')['train']")
    print(f"  ")
    print(f"  # 改为")
    print(f"  train_data = load_from_disk('{cleaned_path}')['train']")
    print(f"")
    print(f"{'='*60}")

if __name__ == '__main__':
    main()