# test_milvus_data.py
"""
Milvus数据验证脚本
用于诊断向量检索问题
"""
import numpy as np
from pymilvus import connections, Collection
from sentence_transformers import SentenceTransformer
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ===================== 配置 =====================
MILVUS_HOST = "180.184.67.7"
MILVUS_PORT = "19530"
MILVUS_DB = "medical_term"
COLLECTION_NAME = "medical_medtext_v2b"
EMBED_MODEL = "moka-ai/m3e-base"

ALL_SECTIONS = ["desc", "cause", "symptom", "check", "recommand_drug", "do_eat", "not_eat"]


# ===================== 测试函数 =====================

def test_1_connection():
    """测试1：连接Milvus"""
    logger.info("=" * 80)
    logger.info("测试1：连接Milvus数据库")
    logger.info("=" * 80)

    try:
        connections.connect(
            alias="default",
            host=MILVUS_HOST,
            port=MILVUS_PORT,
            db_name=MILVUS_DB
        )
        logger.info("✅ 连接成功")

        collection = Collection(COLLECTION_NAME)
        collection.load()

        # 获取集合统计信息
        stats = collection.num_entities
        logger.info(f"✅ 集合加载成功，共有 {stats} 条数据")

        return collection

    except Exception as e:
        logger.error(f"❌ 连接失败: {e}")
        return None


def test_2_section_data(collection):
    """测试2：检查各section的数据量"""
    logger.info("\n" + "=" * 80)
    logger.info("测试2：检查各section的数据量")
    logger.info("=" * 80)

    section_counts = {}

    for section in ALL_SECTIONS:
        try:
            expr = f'section == "{section}"'

            # 使用query查询
            results = collection.query(
                expr=expr,
                output_fields=["disease_name", "section", section],
                limit=5
            )

            count = len(results)
            section_counts[section] = count

            if count > 0:
                logger.info(f"✅ Section '{section}': {count} 条数据")

                # 显示示例数据
                for i, r in enumerate(results[:2], 1):
                    disease = r.get('disease_name', 'N/A')
                    content = r.get(section, 'N/A')

                    # 如果是列表或字典，显示前50个字符
                    if isinstance(content, (list, dict)):
                        content_preview = str(content)[:50] + "..."
                    else:
                        content_preview = str(content)[:50] if content else "空"

                    logger.info(f"   示例{i}: {disease} - {content_preview}")
            else:
                logger.warning(f"⚠️ Section '{section}': 0 条数据")

        except Exception as e:
            logger.error(f"❌ 查询section '{section}' 失败: {e}")
            section_counts[section] = -1

    return section_counts


def test_3_vector_search(collection):
    """测试3：测试向量检索"""
    logger.info("\n" + "=" * 80)
    logger.info("测试3：测试向量检索")
    logger.info("=" * 80)

    # 加载模型
    logger.info(f"加载embedding模型: {EMBED_MODEL}")
    encoder = SentenceTransformer(EMBED_MODEL)

    # 测试查询
    test_queries = {
        "check": "胸痛应该做什么检查",
        "not_eat": "高血压不能吃什么",
        "do_eat": "糖尿病能吃什么",
        "symptom": "感冒有什么症状",
        "recommand_drug": "高血压吃什么药",
    }

    for section, query in test_queries.items():
        logger.info(f"\n--- 测试查询: '{query}' (目标section: {section}) ---")

        # 编码查询
        query_vec = encoder.encode(query, normalize_embeddings=True).astype("float32")
        logger.info(f"查询向量shape: {query_vec.shape}")

        # 测试1：不带section过滤
        try:
            search_params = {"metric_type": "IP", "params": {"nprobe": 32}}

            results = collection.search(
                data=[query_vec],
                anns_field="embedding",
                param=search_params,
                limit=5,
                output_fields=["disease_name", "section", section],
                consistency_level="Bounded"
            )

            logger.info(f"✅ 不带过滤: 找到 {len(results[0])} 条结果")

            if results[0]:
                for i, hit in enumerate(results[0][:3], 1):
                    logger.info(
                        f"   结果{i}: {hit.entity.get('disease_name')} "
                        f"(section={hit.entity.get('section')}, score={hit.score:.4f})"
                    )

        except Exception as e:
            logger.error(f"❌ 不带过滤检索失败: {e}")

        # 测试2：带section过滤
        try:
            expr = f'section == "{section}"'

            results = collection.search(
                data=[query_vec],
                anns_field="embedding",
                param=search_params,
                limit=5,
                expr=expr,
                output_fields=["disease_name", "section", section],
                consistency_level="Bounded"
            )

            count = len(results[0]) if results else 0

            if count > 0:
                logger.info(f"✅ 带section过滤: 找到 {count} 条结果")

                for i, hit in enumerate(results[0][:3], 1):
                    content = hit.entity.get(section, 'N/A')
                    if isinstance(content, (list, dict)):
                        content_preview = str(content)[:50] + "..."
                    else:
                        content_preview = str(content)[:50] if content else "空"

                    logger.info(
                        f"   结果{i}: {hit.entity.get('disease_name')} "
                        f"(score={hit.score:.4f}) - {content_preview}"
                    )
            else:
                logger.warning(f"⚠️ 带section过滤: 找到 0 条结果")

        except Exception as e:
            logger.error(f"❌ 带section过滤检索失败: {e}")


def test_4_specific_disease(collection):
    """测试4：检查特定疾病的数据"""
    logger.info("\n" + "=" * 80)
    logger.info("测试4：检查特定疾病的数据")
    logger.info("=" * 80)

    test_diseases = ["高血压", "糖尿病", "感冒"]

    for disease in test_diseases:
        logger.info(f"\n--- 检查疾病: {disease} ---")

        try:
            expr = f'disease_name == "{disease}"'

            results = collection.query(
                expr=expr,
                output_fields=["disease_name", "section", "check", "not_eat", "do_eat", "symptom"],
                limit=10
            )

            if results:
                logger.info(f"✅ 找到 {len(results)} 条数据")

                # 按section分组
                sections_found = {}
                for r in results:
                    sec = r.get('section')
                    if sec not in sections_found:
                        sections_found[sec] = []
                    sections_found[sec].append(r)

                logger.info(f"包含的sections: {list(sections_found.keys())}")

                # 显示各section的内容
                for sec, items in sections_found.items():
                    content = items[0].get(sec, 'N/A')
                    if isinstance(content, (list, dict)):
                        content_preview = str(content)[:80] + "..."
                    else:
                        content_preview = str(content)[:80] if content else "空"

                    logger.info(f"   {sec}: {content_preview}")
            else:
                logger.warning(f"⚠️ 没有找到疾病 '{disease}' 的数据")

        except Exception as e:
            logger.error(f"❌ 查询失败: {e}")


def test_5_check_field_structure(collection):
    """测试5：检查字段结构"""
    logger.info("\n" + "=" * 80)
    logger.info("测试5：检查字段结构和内容类型")
    logger.info("=" * 80)

    try:
        # 随机取10条数据
        results = collection.query(
            expr="",
            output_fields=["disease_name", "section", "check", "not_eat", "do_eat", "recommand_drug"],
            limit=10
        )

        if results:
            logger.info(f"✅ 成功获取 {len(results)} 条样本数据")

            # 分析字段类型
            field_types = {}
            for r in results:
                for field in ["check", "not_eat", "do_eat", "recommand_drug"]:
                    value = r.get(field)
                    if value is not None:
                        value_type = type(value).__name__

                        if field not in field_types:
                            field_types[field] = {}

                        field_types[field][value_type] = field_types[field].get(value_type, 0) + 1

            logger.info("\n字段类型统计:")
            for field, types in field_types.items():
                logger.info(f"   {field}: {types}")

            # 显示几个示例
            logger.info("\n数据示例:")
            for i, r in enumerate(results[:3], 1):
                logger.info(f"\n   示例{i}: {r.get('disease_name')} (section={r.get('section')})")
                for field in ["check", "not_eat", "do_eat"]:
                    value = r.get(field)
                    if value:
                        if isinstance(value, list):
                            logger.info(f"      {field}: {value[:2]}... (共{len(value)}项)")
                        else:
                            logger.info(f"      {field}: {str(value)[:50]}...")
                    else:
                        logger.info(f"      {field}: 空")
        else:
            logger.warning("⚠️ 没有获取到数据")

    except Exception as e:
        logger.error(f"❌ 查询失败: {e}")


# ===================== 主函数 =====================

def main():
    logger.info("🔍 开始Milvus数据诊断")
    logger.info("=" * 80)

    # 测试1：连接
    collection = test_1_connection()
    if not collection:
        logger.error("❌ 无法连接到Milvus，终止测试")
        return

    # 测试2：各section数据量
    section_counts = test_2_section_data(collection)

    # 测试3：向量检索
    test_3_vector_search(collection)

    # 测试4：特定疾病数据
    test_4_specific_disease(collection)

    # 测试5：字段结构
    test_5_check_field_structure(collection)

    # 总结
    logger.info("\n" + "=" * 80)
    logger.info("📊 诊断总结")
    logger.info("=" * 80)

    logger.info("\nSection数据量统计:")
    for section, count in section_counts.items():
        if count > 0:
            logger.info(f"   ✅ {section}: {count} 条")
        elif count == 0:
            logger.info(f"   ⚠️ {section}: 0 条 (需要检查数据导入)")
        else:
            logger.info(f"   ❌ {section}: 查询失败")

    logger.info("\n🎉 诊断完成")


if __name__ == "__main__":
    main()