import os, time, gc, torch, mmh3
import configparser
import numpy as np
import pandas as pd
from tqdm import tqdm
from typing import List, Tuple

from angle_emb import AnglE
from sentence_transformers import SentenceTransformer
from pymilvus import (
    connections, FieldSchema, CollectionSchema, DataType, Collection, utility
)

MAX_BATCH_SIZE = 32  # 减小批次
OPERATION_DELAY = 0.1  # 等待
FLUSH_INTERVAL = 5  # 刷新
MAX_RETRY = 3  # 失败重试次数
RETRY_DELAY = 2  # 重试等待时间

config = configparser.ConfigParser()
config.read('../config.ini')

HOST = "180.184.67.7"
PORT = "19530"
USER = ""
PASSWORD = ""
DB_NAME = ""

CSV_PATH = config.get('data', 'path')

COLLECTION_TRANSFORMER = "test_perf_trans_safe"
COLLECTION_ESE = "test_perf_ese_safe"

TEST_SAMPLE_SIZE = 200
INSERT_BATCH_SIZE = 20
QUERY_TEST_SIZE = 20
QUERY_TOPK = 5

# 模型配置
TRANSFORMER_MODEL = config.get('data', 'transformer')
ESE_MODEL_PATH = r"E:\Milvus\Milvus\angle_emb\ckpts\minilm-ese\checkpoint-5000"
ESE_COMPRESSION = True
ESE_EMBEDDING_SIZE = 128
ESE_LAYER_INDEX = -1

# 轻量化索引配置
INDEX_TYPE = "FLAT"  # FLAT 索引最安全，适合小数据集
INDEX_PARAMS = {
    "index_type": "FLAT",
    "metric_type": "IP",
    "params": {}
}
SEARCH_PARAMS = {
    "metric_type": "IP",
    "params": {}
}

LEN_ID = 64
LEN_NAME = 256
LEN_SECTION = 32
LEN_XLONG = 4096


def connect_milvus(max_retry: int = 3) -> bool:
    """安全连接 Milvus，带重试机制"""
    for attempt in range(max_retry):
        try:
            # 先断开已有连接
            try:
                connections.disconnect("default")
            except:
                pass

            time.sleep(1)  # 等待清理

            connect_kwargs = {
                "alias": "default",
                "host": HOST,
                "port": PORT,
                "timeout": 10,  # 设置超时
            }

            if USER and PASSWORD:
                connect_kwargs["user"] = USER
                connect_kwargs["password"] = PASSWORD

            if DB_NAME:
                connect_kwargs["db_name"] = DB_NAME

            connections.connect(**connect_kwargs)
            print(f"[Milvus] 连接成功 (尝试 {attempt + 1}/{max_retry})")
            return True

        except Exception as e:
            print(f"[Milvus] 连接失败 (尝试 {attempt + 1}/{max_retry}): {e}")
            if attempt < max_retry - 1:
                print(f"[Milvus] 等待 {RETRY_DELAY}s 后重试...")
                time.sleep(RETRY_DELAY)
            else:
                return False

    return False


def disconnect():
    try:
        connections.disconnect("default")
        print("[Milvus] 连接已断开")
    except Exception as e:
        print(f"[Milvus] 断开连接失败: {e}")


def truncate_bytes(s: str, max_bytes: int) -> str:

    if s is None:
        return ""
    if isinstance(s, float) and np.isnan(s):
        return ""
    s = str(s)
    b = s.encode("utf-8")
    if len(b) <= max_bytes:
        return s
    b = b[:max_bytes]
    while True:
        try:
            return b.decode("utf-8")
        except UnicodeDecodeError as e:
            b = b[:e.start]


def to_str(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    return str(x)


def pk_hash_int64(disease_id: str, content: str, index: int) -> np.int64:
    """生成稳定主键"""
    s = f"{disease_id}|{content}|{index}"
    h1 = np.int64(mmh3.hash(s, 42))
    h2 = np.int64(mmh3.hash(s, 99) & 0xffffffff)
    return np.int64((h1 << 32) ^ h2)


# 模型加载
class TransformerEncoder:
    #Transformer 编码器

    def __init__(self, model_name: str):
        print(f"\n[Transformer] 加载模型: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()
        print(f"[Transformer] 维度: {self.dim}")

    def encode(self, texts: List[str]) -> np.ndarray:
        vecs = self.model.encode(
            texts,
            batch_size=16,  # 减小批次
            show_progress_bar=False,
            normalize_embeddings=True
        )
        return vecs.astype("float32")


class ESEEncoder:
    #ESE 编码器

    def __init__(self, model_path: str):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"\n[ESE] 设备: {device}")
        print(f"[ESE] 加载模型: {model_path}")

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"fuck: {model_path}")

        self.model = AnglE.from_pretrained(
            model_path,
            pooling_strategy='cls',
            train_mode=False
        ).to(device)

        full_dim = self.model.backbone.config.hidden_size
        self.dim = ESE_EMBEDDING_SIZE if ESE_COMPRESSION else full_dim
        print(f"[ESE] 维度: {full_dim} → {self.dim}")

    def encode(self, texts: List[str]) -> np.ndarray:
        encode_params = {
            "to_numpy": True,
            "normalize_embedding": True,
            "prompt": None
        }

        if ESE_COMPRESSION:
            encode_params["embedding_size"] = ESE_EMBEDDING_SIZE

        if ESE_LAYER_INDEX != -1:
            encode_params["layer_index"] = ESE_LAYER_INDEX

        vecs = self.model.encode(texts, **encode_params)
        return vecs.astype("float32")


def drop_collection(collection_name: str):
    try:
        if utility.has_collection(collection_name):
            print(f"[Milvus] 删除集合: {collection_name}")
            coll = Collection(collection_name)

            try:
                coll.release()
                time.sleep(1)
            except:
                pass

            utility.drop_collection(collection_name)
            time.sleep(1)
            print(f"[Milvus] 删除成功")
    except Exception as e:
        print(f"[Milvus] 删除失败: {e}")


def create_test_collection(collection_name: str, dim: int) -> Collection:
    drop_collection(collection_name)

    print(f"[Milvus] 创建集合: {collection_name} (dim={dim})")

    fields = [
        FieldSchema(name="pk", dtype=DataType.INT64, is_primary=True, auto_id=False),
        FieldSchema(name="disease_id", dtype=DataType.VARCHAR, max_length=LEN_ID),
        FieldSchema(name="disease_name", dtype=DataType.VARCHAR, max_length=LEN_NAME),
        FieldSchema(name="section", dtype=DataType.VARCHAR, max_length=LEN_SECTION),
        FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=LEN_XLONG),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=dim),
    ]

    schema = CollectionSchema(fields=fields)
    coll = Collection(
        name=collection_name,
        schema=schema,
        shards_num=1,
        consistency_level="Eventually"  # 使用最终一致性，减轻压力
    )

    print(f"[Milvus] 集合创建成功")
    return coll


# 数据准备
def prepare_test_data(csv_path: str, sample_size: int) -> pd.DataFrame:
    print(f"\n[数据] 加载 CSV: {csv_path}")

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"fuck: {csv_path}")

    df = pd.read_csv(csv_path)

    if len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)

    print(f"[数据] 样本数: {len(df)}")
    return df


def prepare_insert_data(df: pd.DataFrame, section: str = "desc") -> List[Tuple]:
    """准备插入数据"""
    data = []
    for idx, row in df.iterrows():
        disease_id = truncate_bytes(to_str(row.get("disease_id")), LEN_ID)
        disease_name = truncate_bytes(to_str(row.get("name")), LEN_NAME)
        text = truncate_bytes(to_str(row.get(section)), LEN_XLONG)

        if text.strip():
            data.append((disease_id, disease_name, section, text, idx))

    print(f"[数据] 有效记录: {len(data)}")
    return data


def test_insert_performance(
        encoder,
        collection: Collection,
        test_data: List[Tuple],
        batch_size: int
) -> dict:
    print(f"\n{'=' * 60}")
    print(f"插入性能测试")
    print(f"{'=' * 60}")
    print(f"集合: {collection.name}")
    print(f"数据量: {len(test_data)}")
    print(f"批次大小: {batch_size}")
    print(f"{'=' * 60}\n")

    total_insert_time = 0
    total_encode_time = 0
    inserted_count = 0
    batch_count = 0

    for i in tqdm(range(0, len(test_data), batch_size), desc="插入进度"):
        batch = test_data[i:i + batch_size]

        # 准备数据
        pks = []
        disease_ids = []
        disease_names = []
        sections = []
        texts = []

        for disease_id, disease_name, section, text, idx in batch:
            pk = pk_hash_int64(disease_id, text, idx)
            pks.append(pk)
            disease_ids.append(disease_id)
            disease_names.append(disease_name)
            sections.append(section)
            texts.append(text)

        # 编码
        encode_start = time.time()
        try:
            embeddings = encoder.encode(texts)
        except Exception as e:
            print(f"\n[错误] 编码失败: {e}")
            continue
        encode_time = time.time() - encode_start
        total_encode_time += encode_time

        # 插入（带重试）
        entities = [pks, disease_ids, disease_names, sections, texts, embeddings]

        insert_success = False
        for retry in range(MAX_RETRY):
            insert_start = time.time()
            try:
                collection.insert(entities)
                insert_time = time.time() - insert_start
                total_insert_time += insert_time
                inserted_count += len(batch)
                insert_success = True
                break
            except Exception as e:
                print(f"\n[错误] 插入失败 (尝试 {retry + 1}/{MAX_RETRY}): {e}")
                if retry < MAX_RETRY - 1:
                    time.sleep(RETRY_DELAY)

        if not insert_success:
            print(f"\n[警告] 批次 {i // batch_size} 插入失败，跳过")
            continue

        # 定期刷新
        batch_count += 1
        if batch_count % FLUSH_INTERVAL == 0:
            try:
                collection.flush()
                print(f"\n[插入] 已刷新 {inserted_count} 条记录")
            except Exception as e:
                print(f"\n[警告] 刷新失败: {e}")

        # 延迟，避免过载
        time.sleep(OPERATION_DELAY)

        # 清理内存
        del embeddings
        if batch_count % 10 == 0:
            gc.collect()

    # 最终刷盘
    print("\n[插入] 最终刷盘...")
    flush_start = time.time()
    try:
        collection.flush()
        flush_time = time.time() - flush_start
        print(f"[插入] 刷盘完成 ({flush_time:.2f}s)")
    except Exception as e:
        print(f"[插入] 刷盘失败: {e}")
        flush_time = 0

    # 创建索引
    print(f"[插入] 创建索引 ({INDEX_TYPE})...")
    index_start = time.time()
    try:
        collection.create_index(field_name="embedding", index_params=INDEX_PARAMS)
        index_time = time.time() - index_start
        print(f"[插入] 索引创建完成 ({index_time:.2f}s)")
    except Exception as e:
        print(f"[插入] 索引创建失败: {e}")
        index_time = 0

    # 加载到内存
    print("[插入] 加载集合...")
    load_start = time.time()
    try:
        collection.load()
        load_time = time.time() - load_start
        print(f"[插入] 加载完成 ({load_time:.2f}s)")
    except Exception as e:
        print(f"[插入] 加载失败: {e}")
        load_time = 0

    total_time = total_encode_time + total_insert_time + flush_time + index_time + load_time

    results = {
        "total_records": inserted_count,
        "encode_time": total_encode_time,
        "insert_time": total_insert_time,
        "flush_time": flush_time,
        "index_time": index_time,
        "load_time": load_time,
        "total_time": total_time,
        "records_per_sec": inserted_count / total_time if total_time > 0 else 0,
        "insert_per_sec": inserted_count / total_insert_time if total_insert_time > 0 else 0,
    }

    return results

def query_performance(
        encoder,
        collection: Collection,
        test_queries: List[str],
        topk: int
) -> dict:
    print(f"\n{'=' * 60}")
    print(f"查询性能测试")
    print(f"{'=' * 60}")
    print(f"集合:   {collection.name}")
    print(f"查询数: {len(test_queries)}")
    print(f"Top K:  {topk}")
    print(f"{'=' * 60}\n")

    encode_times = []
    search_times = []
    success_count = 0

    for idx, query in enumerate(tqdm(test_queries, desc="查询进度")):
        # 编码查询
        encode_start = time.time()
        try:
            query_vec = encoder.encode([query])
            encode_time = time.time() - encode_start
            encode_times.append(encode_time)
        except Exception as e:
            print(f"\n[错误] 查询 {idx} 编码失败: {e}")
            continue

        # 搜索（带重试）
        search_success = False
        for retry in range(MAX_RETRY):
            search_start = time.time()
            try:
                results = collection.search(
                    data=query_vec,
                    anns_field="embedding",
                    param=SEARCH_PARAMS,
                    limit=topk,
                    output_fields=["disease_id", "disease_name"]
                )
                search_time = time.time() - search_start
                search_times.append(search_time)
                success_count += 1
                search_success = True
                break
            except Exception as e:
                print(f"\n[错误] 查询 {idx} 失败 (尝试 {retry + 1}/{MAX_RETRY}): {e}")
                if retry < MAX_RETRY - 1:
                    time.sleep(RETRY_DELAY)

        if not search_success:
            print(f"\n[警告] 查询 {idx} 失败，跳过")

        # 延迟
        time.sleep(OPERATION_DELAY)

    if len(encode_times) == 0 or len(search_times) == 0:
        print("\n[错误] 没有成功的查询")
        return {
            "query_count": 0,
            "avg_encode_time": 0,
            "avg_search_time": 0,
            "avg_total_time": 0,
            "qps": 0,
            "search_qps": 0,
        }

    avg_encode_time = np.mean(encode_times)
    avg_search_time = np.mean(search_times)
    avg_total_time = avg_encode_time + avg_search_time

    results = {
        "query_count": success_count,
        "avg_encode_time": avg_encode_time,
        "avg_search_time": avg_search_time,
        "avg_total_time": avg_total_time,
        "qps": 1.0 / avg_total_time if avg_total_time > 0 else 0,
        "search_qps": 1.0 / avg_search_time if avg_search_time > 0 else 0,
    }

    return results


# 结果
def print_results(name: str, insert_results: dict, query_results: dict):
    print(f"\n{'=' * 70}")
    print(f"[{name}] 性能测试结果")
    print(f"{'=' * 70}")

    print(f"\n 插入性能")
    print(f"  总记录数:      {insert_results['total_records']:,}")
    print(f"  编码时间:      {insert_results['encode_time']:.2f}s")
    print(f"  插入时间:      {insert_results['insert_time']:.2f}s")
    print(f"  总时间:        {insert_results['total_time']:.2f}s")
    print(f"  整体吞吐:      {insert_results['records_per_sec']:.2f} records/sec")

    print(f"\n 查询性能")
    print(f"  查询次数:      {query_results['query_count']}")
    print(f"  平均编码:      {query_results['avg_encode_time'] * 1000:.2f}ms")
    print(f"  平均搜索:      {query_results['avg_search_time'] * 1000:.2f}ms")
    print(f"  平均总时间:    {query_results['avg_total_time'] * 1000:.2f}ms")
    print(f"  QPS:           {query_results['qps']:.2f} queries/sec")

    print(f"{'=' * 70}")


def print_comparison(t_insert: dict, e_insert: dict, t_query: dict, e_query: dict):

    print(f"\n{'=' * 70}")
    print(f"性能对比总结")
    print(f"{'=' * 70}")

    print(f"\n【插入性能对比】")
    if t_insert['total_time'] > 0 and e_insert['total_time'] > 0:
        speedup = t_insert['total_time'] / e_insert['total_time']
        print(f"  ESE 速度提升:  {speedup:.2f}x")

    print(f"\n【查询性能对比】")
    if t_query['avg_total_time'] > 0 and e_query['avg_total_time'] > 0:
        speedup = t_query['avg_total_time'] / e_query['avg_total_time']
        print(f"  ESE 速度提升:  {speedup:.2f}x")

    print(f"{'=' * 70}")

def main():
    print("=" * 80)
    print("  Milvus 性能测试")
    print("=" * 80)

    # 连接
    if not connect_milvus():
        print("\n fucking connection")
        return

    try:
        # 加载模型
        print("\n" + "=" * 60)
        print("加载模型")
        print("=" * 60)

        transformer_encoder = TransformerEncoder(TRANSFORMER_MODEL)
        ese_encoder = ESEEncoder(ESE_MODEL_PATH)

        # 准备数据
        print("\n" + "=" * 60)
        print("准备测试数据")
        print("=" * 60)

        df = prepare_test_data(CSV_PATH, TEST_SAMPLE_SIZE)
        test_data = prepare_insert_data(df, section="desc")

        if len(test_data) == 0:
            print("fucking data")
            return

        query_indices = np.random.choice(
            len(test_data),
            min(QUERY_TEST_SIZE, len(test_data)),
            replace=False
        )
        test_queries = [test_data[i][3] for i in query_indices]

        # Transformer 测试
        print("\n" + "=" * 80)
        print("  Transformer 测试")
        print("=" * 80)

        coll_t = create_test_collection(COLLECTION_TRANSFORMER, transformer_encoder.dim)
        t_insert = test_insert_performance(transformer_encoder, coll_t, test_data, INSERT_BATCH_SIZE)
        time.sleep(2)  # 休息
        t_query = query_performance(transformer_encoder, coll_t, test_queries, QUERY_TOPK)
        print_results("Transformer", t_insert, t_query)

        # 释放资源
        try:
            coll_t.release()
            time.sleep(2)
        except:
            pass

        # ESE 测试
        print("\n" + "=" * 80)
        print("  ESE 测试")
        print("=" * 80)

        coll_e = create_test_collection(COLLECTION_ESE, ese_encoder.dim)
        e_insert = test_insert_performance(ese_encoder, coll_e, test_data, INSERT_BATCH_SIZE)
        time.sleep(2)  # 休息
        e_query = query_performance(ese_encoder, coll_e, test_queries, QUERY_TOPK)
        print_results("ESE", e_insert, e_query)

        # 对比
        print_comparison(t_insert, e_insert, t_query, e_query)

        # 存储对比
        print(f"\n{'=' * 70}")
        print(f"存储对比")
        print(f"{'=' * 70}")
        print(f"维度: {transformer_encoder.dim} → {ese_encoder.dim}")
        print(f"压缩率: {(1 - ese_encoder.dim / transformer_encoder.dim) * 100:.1f}%")
        print(f"{'=' * 70}")

    except Exception as e:
        print(f"\n fuck: {e}")
        import traceback
        traceback.print_exc()

    finally:
        # 清理
        print("\n[清理] 删除测试集合...")
        time.sleep(2)
        drop_collection(COLLECTION_TRANSFORMER)
        drop_collection(COLLECTION_ESE)

        # 断开连接
        disconnect()

        print("\n" + "=" * 80)
        print("  测试完成")
        print("=" * 80)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n fucking error {e}")
        import traceback

        traceback.print_exc()
        disconnect()
