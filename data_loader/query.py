import os
import json
import numpy as np
import pandas as pd
from tqdm import tqdm
import mmh3

from sentence_transformers import SentenceTransformer
from pymilvus import (
    connections, FieldSchema, CollectionSchema, DataType, Collection, utility
)

# ===================== 基本配置 =====================
HOST = "180.184.67.7"    # ← 按你的环境修改
PORT = "19530"
USER = ""                  # 如启用鉴权，填用户名
PASSWORD = ""              # 如启用鉴权，填密码
DB_NAME = "medical_term"   # 也可用 "default"

# Windows 路径用原始字符串或双反斜杠
CSV_PATH = r"E:\Milvus\Milvus\data\medical_output.csv"

COLLECTION = "medical_medtext_v2b"
DROP_IF_EXISTS = False           # 若改了字段长度/类型需重建设 True
SHARDS_NUM = 2
PARTITIONS = ["desc", "cause", "symptom"]   # 按需加载，降低内存

# 中文向量模型
MODEL_NAME = "moka-ai/m3e-base"  # 768 维；可换 text2vec 等
BATCH = 800                      # 批量写入大小

# —— 4GB 内存推荐 IVF_SQ8；小分区才考虑 HNSW
INDEX_PRESET = "IVF_SQ8"  # 备选: "HNSW"
INDEX_PARAMS_MAP = {
    "HNSW":    {"index_type": "HNSW",    "metric_type": "IP", "params": {"M": 16, "efConstruction": 200}},
    "IVF_SQ8": {"index_type": "IVF_SQ8", "metric_type": "IP", "params": {"nlist": 8192}},
}
SEARCH_PARAMS_MAP = {
    "HNSW":    {"metric_type": "IP", "params": {"ef": 128}},
    "IVF_SQ8": {"metric_type": "IP", "params": {"nprobe": 32}},
}

# ===================== VARCHAR 长度（字节） =====================
# 注意：Milvus 的 VARCHAR max_length 按「字节」计，UTF-8 中文≈3 字节/字符
LEN_ID = 64
LEN_NAME = 256
LEN_SECTION = 32
LEN_SHORT = 256
LEN_MED = 1024
LEN_LONG = 4096
LEN_XLONG = 65535   # 如仍超长可改 65535，同时 DROP_IF_EXISTS=True 重建

# =============== 工具函数（含字节截断） ===============
def connect_milvus():
    connections.connect(alias="default", host=HOST, port=PORT, user=USER, password=PASSWORD, db_name=DB_NAME)

def embedder(model_name: str):
    model = SentenceTransformer(model_name)
    dim = model.get_sentence_embedding_dimension()
    def _encode(texts):
        # 归一化：使 IP ≈ 余弦
        vecs = model.encode(texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        return vecs.astype("float32")
    return _encode, dim

def truncate_bytes(s: str, max_bytes: int) -> str:
    """按 UTF-8 字节安全截断，避免 VARCHAR 超长。"""
    if s is None:
        return ""
    if isinstance(s, float) and np.isnan(s):
        return ""
    s = str(s)
    b = s.encode("utf-8")
    if len(b) <= max_bytes:
        return s
    b = b[:max_bytes]
    # 防止截断到半个多字节字符：回退到完整边界
    while True:
        try:
            return b.decode("utf-8")
        except UnicodeDecodeError as e:
            b = b[:e.start]

def to_str(x):  # 简单转字符串
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    return str(x)

def to_json_str(x):
    """多值字段统一保存为 JSON 字符串。"""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "[]"
    s = str(x).strip()
    if not s:
        return "[]"
    # 尝试原生 JSON
    try:
        j = json.loads(s)
        return json.dumps(j, ensure_ascii=False)
    except Exception:
        pass
    # 常见分隔符切分
    for sep in ["、", "，", ",", ";", "；", "|", " "]:
        s = s.replace(sep, "｜")
    arr = [t.strip() for t in s.split("｜") if t.strip()]
    return json.dumps(arr, ensure_ascii=False)

def parse_list(x):
    """symptom 按条展开：返回 list[str]"""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return []
    s = str(x).strip()
    if not s:
        return []
    try:
        j = json.loads(s)
        if isinstance(j, list):
            return [str(t).strip() for t in j if str(t).strip()]
    except Exception:
        pass
    for sep in ["、", "，", ",", ";", "；", "|", " "]:
        s = s.replace(sep, "｜")
    return [t.strip() for t in s.split("｜") if t.strip()]

def pk_hash_int64(disease_id: str, section: str, content: str) -> np.int64:
    """稳定主键：disease_id | section | content（三者组合）。"""
    s = f"{disease_id}|{section}|{content}"
    h1 = np.int64(mmh3.hash(s, 42))
    h2 = np.int64(mmh3.hash(s, 99) & 0xffffffff)
    return np.int64((h1 << 32) ^ h2)

def build_row_fields(r: pd.Series) -> dict:
    """将 CSV 一行转换为 schema 需要的所有字段（不含 section/embedding/pk/symptom_item）。"""
    row = {}
    row["disease_id"] = truncate_bytes(to_str(r.get("disease_id")), LEN_ID)
    row["disease_name"] = truncate_bytes(to_str(r.get("name")), LEN_NAME)

    # 原始字段（全部按字节截断）
    row["name"] = truncate_bytes(to_str(r.get("name")), LEN_NAME)
    row["desc"] = truncate_bytes(to_str(r.get("desc")), LEN_XLONG)
    row["category"] = truncate_bytes(to_json_str(r.get("category")), LEN_LONG)
    row["prevent"] = truncate_bytes(to_str(r.get("prevent")), LEN_XLONG)
    row["cause"] = truncate_bytes(to_str(r.get("cause")), LEN_XLONG)
    row["symptom"] = truncate_bytes(to_json_str(r.get("symptom")), LEN_LONG)

    row["yibao_status"] = truncate_bytes(to_str(r.get("yibao_status")), LEN_SHORT)
    row["get_prob"] = truncate_bytes(to_str(r.get("get_prob")), LEN_SHORT)
    row["get_way"] = truncate_bytes(to_str(r.get("get_way")), LEN_SHORT)
    row["acompany"] = truncate_bytes(to_json_str(r.get("acompany")), LEN_LONG)
    row["cure_department"] = truncate_bytes(to_json_str(r.get("cure_department")), LEN_LONG)
    row["cure_way"] = truncate_bytes(to_json_str(r.get("cure_way")), LEN_LONG)
    row["cure_lasttime"] = truncate_bytes(to_str(r.get("cure_lasttime")), LEN_SHORT)
    row["cured_prob"] = truncate_bytes(to_str(r.get("cured_prob")), LEN_SHORT)
    row["cost_money"] = truncate_bytes(to_str(r.get("cost_money")), LEN_MED)
    row["check"] = truncate_bytes(to_json_str(r.get("check")), LEN_LONG)
    row["recommand_drug"] = truncate_bytes(to_json_str(r.get("recommand_drug")), LEN_LONG)
    row["drug_detail"] = truncate_bytes(to_str(r.get("drug_detail")), LEN_XLONG)
    row["easy_get"] = truncate_bytes(to_json_str(r.get("easy_get")), LEN_LONG)
    row["common_drug"] = truncate_bytes(to_json_str(r.get("common_drug")), LEN_LONG)
    row["do_eat"] = truncate_bytes(to_json_str(r.get("do_eat")), LEN_LONG)
    row["not_eat"] = truncate_bytes(to_json_str(r.get("not_eat")), LEN_LONG)
    row["recommand_eat"] = truncate_bytes(to_json_str(r.get("recommand_eat")), LEN_LONG)
    return row

def ensure_collection(model_dim: int) -> Collection:
    """创建或复用集合与分区（不含 text 字段）。"""
    if utility.has_collection(COLLECTION):
        if DROP_IF_EXISTS:
            print(f"[Milvus] Drop existing collection: {COLLECTION}")
            utility.drop_collection(COLLECTION)
        else:
            print(f"[Milvus] Collection exists: {COLLECTION}")
            coll = Collection(COLLECTION)
            for p in PARTITIONS:
                if not utility.has_partition(COLLECTION, p):
                    coll.create_partition(p)
            return coll

    print(f"[Milvus] Create collection: {COLLECTION}")
    fields = [
        FieldSchema(name="pk", dtype=DataType.INT64, is_primary=True, auto_id=False),
        FieldSchema(name="disease_id", dtype=DataType.VARCHAR, max_length=LEN_ID),
        FieldSchema(name="disease_name", dtype=DataType.VARCHAR, max_length=LEN_NAME),
        FieldSchema(name="section", dtype=DataType.VARCHAR, max_length=LEN_SECTION),

        FieldSchema(name="name", dtype=DataType.VARCHAR, max_length=LEN_NAME),
        FieldSchema(name="desc", dtype=DataType.VARCHAR, max_length=LEN_XLONG),
        FieldSchema(name="category", dtype=DataType.VARCHAR, max_length=LEN_LONG),
        FieldSchema(name="prevent", dtype=DataType.VARCHAR, max_length=LEN_XLONG),
        FieldSchema(name="cause", dtype=DataType.VARCHAR, max_length=LEN_XLONG),
        FieldSchema(name="symptom", dtype=DataType.VARCHAR, max_length=LEN_LONG),
        FieldSchema(name="symptom_item", dtype=DataType.VARCHAR, max_length=LEN_MED),

        FieldSchema(name="yibao_status", dtype=DataType.VARCHAR, max_length=LEN_SHORT),
        FieldSchema(name="get_prob", dtype=DataType.VARCHAR, max_length=LEN_SHORT),
        FieldSchema(name="get_way", dtype=DataType.VARCHAR, max_length=LEN_SHORT),
        FieldSchema(name="acompany", dtype=DataType.VARCHAR, max_length=LEN_LONG),
        FieldSchema(name="cure_department", dtype=DataType.VARCHAR, max_length=LEN_LONG),
        FieldSchema(name="cure_way", dtype=DataType.VARCHAR, max_length=LEN_LONG),
        FieldSchema(name="cure_lasttime", dtype=DataType.VARCHAR, max_length=LEN_SHORT),
        FieldSchema(name="cured_prob", dtype=DataType.VARCHAR, max_length=LEN_SHORT),
        FieldSchema(name="cost_money", dtype=DataType.VARCHAR, max_length=LEN_MED),
        FieldSchema(name="check", dtype=DataType.VARCHAR, max_length=LEN_LONG),
        FieldSchema(name="recommand_drug", dtype=DataType.VARCHAR, max_length=LEN_LONG),
        FieldSchema(name="drug_detail", dtype=DataType.VARCHAR, max_length=LEN_XLONG),
        FieldSchema(name="easy_get", dtype=DataType.VARCHAR, max_length=LEN_LONG),
        FieldSchema(name="common_drug", dtype=DataType.VARCHAR, max_length=LEN_LONG),
        FieldSchema(name="do_eat", dtype=DataType.VARCHAR, max_length=LEN_LONG),
        FieldSchema(name="not_eat", dtype=DataType.VARCHAR, max_length=LEN_LONG),
        FieldSchema(name="recommand_eat", dtype=DataType.VARCHAR, max_length=LEN_LONG),

        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=model_dim),
    ]
    schema = CollectionSchema(fields=fields, description="Medical text embeddings; Plan-B without 'text' column")
    coll = Collection(name=COLLECTION, schema=schema, shards_num=SHARDS_NUM, consistency_level="Bounded")
    for p in PARTITIONS:
        if not utility.has_partition(COLLECTION, p):
            coll.create_partition(p)
    return coll

def upsert_supported(coll: Collection) -> bool:
    return hasattr(coll, "upsert")

def delete_by_pks(coll: Collection, pks: list, partition_name: str = None):
    if not pks:
        return
    CH = 1000
    for i in range(0, len(pks), CH):
        chunk = pks[i:i+CH]
        expr = f"pk in [{','.join(str(int(x)) for x in chunk)}]"
        coll.delete(expr=expr, partition_name=partition_name)

def write_rows(coll: Collection, data, partition_name=None):
    if upsert_supported(coll):
        coll.upsert(data=data, partition_name=partition_name)
    else:
        delete_by_pks(coll, data[0], partition_name=partition_name)  # data[0] 是 pk 列
        coll.insert(data, partition_name=partition_name)
def main():
    # 连接
    connect_milvus()

    # 模型
    encode, dim = embedder(MODEL_NAME)
    print(f"[Model] {MODEL_NAME}, dim={dim}")

    # 集合
    coll = ensure_collection(dim)
    can_upsert = upsert_supported(coll)
    print(f"[Milvus] upsert supported: {can_upsert}")

    # 可选：搜索示例（只搜 symptom）
    # q_emb = embedder(MODEL_NAME)[0](["发热 胸痛 呼吸困难"])
    queries = ["发热 胸痛", "头痛 恶心", "咳嗽 咳痰"]
    q_emb = embedder(MODEL_NAME)[0](queries)  # shape=(3, 768)
    res = coll.search(
        data=q_emb,
        anns_field="embedding",
        param=SEARCH_PARAMS_MAP[INDEX_PRESET],
        limit=10,
       expr='section == "symptom"',
        output_fields=["disease_id", "disease_name", "section", "symptom_item"],
        # consistency_level="Strong"
    )
    for hits in res:
        for h in hits:
            print(f"{h.score:.4f}", h.entity.get("disease_id"), h.entity.get("disease_name"),
                  h.entity.get("section"), h.entity.get("symptom_item"))

if __name__ == "__main__":
    main()