import time
import configparser
import numpy as np
import pandas as pd
from typing import List, Tuple
import torch
from sentence_transformers import SentenceTransformer
from angle_emb import AnglE

# 初始化并读取配置文件
config = configparser.ConfigParser()
config.read('../config.ini')

CSV_PATH = config.get('data', 'path')
TRANSFORMER_MODEL = config.get('data', 'transformer')
ESE_MODEL_PATH = r"E:/Milvus/Milvus/angle_emb/ckpts/minilm-ese/checkpoint-5000"
ESE_EMBEDDING_SIZE = 128

TEST_SIZE = 100
BATCH_SIZE = 32


def load_test_data(csv_path: str, sample_size: int) -> List[str]:
    """加载测试数据"""
    print(f"Loading test data: {csv_path}")
    df = pd.read_csv(csv_path)

    texts = []
    for idx, row in df.iterrows():
        if len(texts) >= sample_size:
            break
        desc = str(row.get("desc", "")).strip()
        if desc and desc != "nan":
            texts.append(desc[:500])

    print(f"Loaded {len(texts)} samples\n")
    return texts


def test_transformer(model_name: str, texts: List[str], batch_size: int) -> Tuple[np.ndarray, float]:
    print("=" * 60)
    print(f"Testing: Transformer ({model_name})")
    print("=" * 60)

    print("Loading model...")
    model = SentenceTransformer(model_name)
    dim = model.get_sentence_embedding_dimension()
    print(f"Model loaded. Dimension: {dim}\n")

    print("Encoding texts...")
    start = time.time()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True
    )
    duration = time.time() - start

    embeddings = embeddings.astype("float32")

    speed = len(texts) / duration
    size_per_vec = embeddings[0].nbytes
    total_size_mb = (len(embeddings) * size_per_vec) / 1024 / 1024

    print(f"\n[Results]")
    print(f"  Encoding time: {duration:.2f} seconds")
    print(f"  Encoding speed: {speed:.2f} vectors/sec")
    print(f"  Vector dimension: {dim}")
    print(f"  Size per vector: {size_per_vec} bytes")
    print(f"  Total size: {total_size_mb:.2f} MB")
    print(f"  Avg L2 norm: {np.mean([np.linalg.norm(v) for v in embeddings]):.4f}")
    print("=" * 60 + "\n")

    return embeddings, duration


def test_ese(model_path: str, embedding_size: int, texts: List[str], batch_size: int) -> Tuple[np.ndarray, float]:
    #ESE
    print("=" * 60)
    print(f"Testing: AnglE ESE (compressed to {embedding_size}d)")
    print("=" * 60)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    print("Loading model...")
    model = AnglE.from_pretrained(
        model_path,
        pooling_strategy='cls',
        train_mode=False
    ).to(device)
    print(f"Model loaded. Compressed dimension: {embedding_size}\n")

    print("Encoding texts...")
    start = time.time()
    # AnglE自动处理批次
    embeddings = model.encode(
        texts,
        to_numpy=True,
        normalize_embedding=True,
        embedding_size=embedding_size
    )
    duration = time.time() - start

    embeddings = embeddings.astype("float32")

    # 计算统计信息
    speed = len(texts) / duration
    size_per_vec = embeddings[0].nbytes
    total_size_mb = (len(embeddings) * size_per_vec) / 1024 / 1024

    print(f"\n[Results]")
    print(f"  Encoding time: {duration:.2f} seconds")
    print(f"  Encoding speed: {speed:.2f} vectors/sec")
    print(f"  Vector dimension: {embedding_size}")
    print(f"  Size per vector: {size_per_vec} bytes")
    print(f"  Total size: {total_size_mb:.2f} MB")
    print(f"  Avg L2 norm: {np.mean([np.linalg.norm(v) for v in embeddings]):.4f}")
    print("=" * 60 + "\n")

    return embeddings, duration


def print_comparison(trans_time: float, ese_time: float, trans_dim: int, ese_dim: int, num_samples: int):
    print("\n" + "=" * 60)
    print("QUICK PERFORMANCE COMPARISON")
    print("=" * 60)

    trans_speed = num_samples / trans_time
    ese_speed = num_samples / ese_time

    speed_improvement = ((ese_speed - trans_speed) / trans_speed) * 100
    time_reduction = ((trans_time - ese_time) / trans_time) * 100
    size_reduction = ((trans_dim - ese_dim) / trans_dim) * 100

    print(f"\n[Encoding Speed]")
    print(f"  Transformer: {trans_speed:.2f} vec/s")
    print(f"  ESE:         {ese_speed:.2f} vec/s")
    print(f"  → Improvement: {speed_improvement:+.1f}%")

    print(f"\n[Encoding Time]")
    print(f"  Transformer: {trans_time:.2f}s")
    print(f"  ESE:         {ese_time:.2f}s")
    print(f"  → Reduction: {time_reduction:+.1f}%")

    print(f"\n[Vector Size]")
    print(f"  Transformer: {trans_dim} dimensions")
    print(f"  ESE:         {ese_dim} dimensions")
    print(f"  → Reduction: {size_reduction:.1f}%")

    print(f"\n[Storage Estimate for 1M vectors]")
    trans_storage = (trans_dim * 4) * 1_000_000 / 1024 / 1024 / 1024
    ese_storage = (ese_dim * 4) * 1_000_000 / 1024 / 1024 / 1024
    print(f"  Transformer: {trans_storage:.2f} GB")
    print(f"  ESE:         {ese_storage:.2f} GB")
    print(f"  → Saved: {trans_storage - ese_storage:.2f} GB")

    print(f"\n[Expected Performance for Full Dataset]")
    full_samples = 10000  # 假设全量数据
    trans_full_time = full_samples / trans_speed
    ese_full_time = full_samples / ese_speed
    print(f"  For {full_samples} samples:")
    print(f"    Transformer: ~{trans_full_time:.1f}s ({trans_full_time / 60:.1f} min)")
    print(f"    ESE:         ~{ese_full_time:.1f}s ({ese_full_time / 60:.1f} min)")
    print(f"    → Time saved: ~{trans_full_time - ese_full_time:.1f}s")

    print("\n" + "=" * 60)

    # 综合评分
    print("\n[Summary]")
    if speed_improvement > 20 and size_reduction > 50:
        print("  ESE shows SIGNIFICANT performance advantages!")
        print("  - Much faster encoding")
        print("  - Much smaller vectors")
        print("  → Recommended for production use")
    elif speed_improvement > 0 and size_reduction > 50:
        print("  ESE shows GOOD performance advantages!")
        print("  - Faster encoding")
        print("  - Much smaller vectors")
        print("  → Suitable for production use")
    else:
        print("  ESE shows MODERATE advantages")
        print("  → Need further testing with larger dataset")

    print("=" * 60)


def main():
    """主测试流程"""
    print("\n" + "=" * 60)
    print("QUICK PERFORMANCE TEST: Transformer vs ESE")
    print("=" * 60)
    print(f"Test size: {TEST_SIZE} samples")
    print(f"Batch size: {BATCH_SIZE}")
    print("=" * 60 + "\n")

    # 加载测试数据
    texts = load_test_data(CSV_PATH, TEST_SIZE)

    # 测试 Transformer
    trans_embeddings, trans_time = test_transformer(
        TRANSFORMER_MODEL,
        texts,
        BATCH_SIZE
    )

    # 测试 ESE
    ese_embeddings, ese_time = test_ese(
        ESE_MODEL_PATH,
        ESE_EMBEDDING_SIZE,
        texts,
        BATCH_SIZE
    )

    # 打印对比
    print_comparison(
        trans_time,
        ese_time,
        trans_embeddings.shape[1],
        ese_embeddings.shape[1],
        len(texts)
    )

    # 可选：简单的语义相似度测试
    if len(texts) >= 2:
        print("\n[Semantic Similarity Test]")
        print("Testing if ESE preserves semantic similarity...")

        # 计算第一个和第二个样本的相似度
        trans_sim = np.dot(trans_embeddings[0], trans_embeddings[1])
        ese_sim = np.dot(ese_embeddings[0], ese_embeddings[1])

        print(f"  Transformer similarity: {trans_sim:.4f}")
        print(f"  ESE similarity:         {ese_sim:.4f}")
        print(f"  Difference:             {abs(trans_sim - ese_sim):.4f}")

        if abs(trans_sim - ese_sim) < 0.1:
            print("Semantic similarity well preserved!")
        else:
            print(" Semantic similarity may be affected")

    print("\n" + "=" * 60)
    print("test completed!")
    print("=" * 60)
    print("\nTo run full test with Milvus insertion:")
    print("  python milvus_performance_test.py")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
