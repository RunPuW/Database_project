import numpy as np
from pymilvus import (
    connections,
    FieldSchema,
    CollectionSchema,
    DataType,
    Collection,
    utility
)
from sklearn.metrics.pairwise import cosine_similarity
import uuid

# ============================
# 基本配置
# ============================
HOST = "180.184.67.7"
PORT = "19530"
USER = ""  # 如果启用鉴权，请填写用户名
PASSWORD = ""  # 如果启用鉴权，请填写密码
COLLECTION = "medical_medtext"
BATCH = 1000  # 每批插入的记录数
SHARDS_NUM = 2  # 切分数

# 字段定义
LEN_ID = 64
LEN_NAME = 256
LEN_SECTION = 32
LEN_TEXT = 4096
LEN_LONG_TEXT = 16384


# ============================
# 连接 Milvus
# ============================
def connect_milvus():
    print(f"[Milvus] Connecting {HOST}:{PORT} ...")
    connections.connect(alias="default", host=HOST, port=PORT, user=USER, password=PASSWORD)


# ============================
# 获取相似度并去重
# ============================
def is_duplicate(new_text, existing_texts, threshold=0.8):
    """
    判断新文本是否与已有文本重复，基于余弦相似度计算。
    如果新文本与已有文本的相似度大于阈值，则认为是重复的。
    """
    if not existing_texts:
        return False

    # 计算相似度
    new_vec = encode([new_text])[0]  # 新文本向量
    existing_vecs = encode(existing_texts)

    similarities = cosine_similarity([new_vec], existing_vecs)
    max_similarity = max(similarities[0])

    return max_similarity >= threshold


# ============================
# 编码器（转换文本为向量）
# ============================
def encode(texts):
    # 使用预训练的 SentenceTransformer 模型进行编码
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer('paraphrase-MiniLM-L6-v2')
    embeddings = model.encode(texts, convert_to_numpy=True)
    return embeddings


# ============================
# 确保集合存在并创建（如果不存在）
# ============================
def ensure_collection(dim):
    if utility.has_collection(COLLECTION):
        print(f"[Milvus] Collection {COLLECTION} exists.")
        coll = Collection(COLLECTION)
        return coll
    print(f"[Milvus] Creating collection {COLLECTION}")
    fields = [
        FieldSchema(name="pk", dtype=DataType.INT64, is_primary=True, auto_id=False),
        FieldSchema(name="disease_id", dtype=DataType.VARCHAR, max_length=LEN_ID),
        FieldSchema(name="disease_name", dtype=DataType.VARCHAR, max_length=LEN_NAME),
        FieldSchema(name="section", dtype=DataType.VARCHAR, max_length=LEN_SECTION),
        FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=LEN_TEXT),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=dim)
    ]
    schema = CollectionSchema(fields, description="Medical text embeddings")
    coll = Collection(name=COLLECTION, schema=schema, shards_num=SHARDS_NUM, consistency_level="Bounded")
    return coll


# ============================
# 插入数据
# ============================
def insert_data(coll, data, texts, embeddings):
    """
    插入数据到 Milvus 集合中
    """
    # 生成主键（假设你是基于疾病 ID 和症状描述来生成主键）
    pks = [uuid.uuid4().int & (1 << 64) - 1 for _ in range(len(data))]

    # 插入数据
    entities = [
        pks,  # 主键
        [d['disease_id'] for d in data],
        [d['disease_name'] for d in data],
        [d['section'] for d in data],
        texts,  # 文本
        embeddings,  # 向量
    ]
    coll.insert(entities)
    coll.flush()


# ============================
# 删除数据
# ============================
def delete_data(coll, pks):
    """
    删除数据：根据主键删除数据
    """
    coll.delete(f"pk in {pks}")
    coll.flush()


# ============================
# 更新数据
# ============================
def update_data(coll, data, texts, embeddings, pks):
    """
    更新数据：根据主键更新现有数据
    """
    delete_data(coll, pks)
    insert_data(coll, data, texts, embeddings)


# ============================
# 查询数据
# ============================
def query_data(coll, query_text, top_k=5):
    """
    基于查询文本获取最相关的记录
    """
    query_embedding = encode([query_text])
    res = coll.search(query_embedding, "embedding", param={"metric_type": "IP", "ef": 50}, limit=top_k)
    return res


# ============================
# 示例：执行插入、查询、更新、删除操作
# ============================
def main():
    connect_milvus()
    dim = 384  # 示例维度
    coll = ensure_collection(dim)

    # 假设这是新数据
    new_data = [
        {"disease_id": "D001", "disease_name": "疾病1", "section": "desc", "text": "这是一个描述疾病1的文本内容"},
        {"disease_id": "D002", "disease_name": "疾病2", "section": "desc", "text": "这是一个描述疾病2的文本内容"},
    ]
    texts = [d["text"] for d in new_data]

    # 插入前去重，检查文本是否重复
    existing_texts = ["已有疾病1的描述", "已有疾病2的描述"]  # 你可以从 Milvus 中查询现有文本
    if is_duplicate(new_data[0]["text"], existing_texts):
        print("文本重复，跳过插入")
    else:
        embeddings = encode(texts)
        insert_data(coll, new_data, texts, embeddings)

    # 查询数据
    query_text = "关于疾病1的描述"
    results = query_data(coll, query_text)
    print(f"查询结果：{results}")

    # 更新数据
    update_data(coll, new_data, texts, embeddings, pks=[123456])

    # 删除数据
    delete_data(coll, pks=[123456])


if __name__ == "__main__":
    main()
