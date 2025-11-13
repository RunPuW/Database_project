# -*- coding: utf-8 -*-
"""
医疗智能问答系统
实现从NER识别 -> 知识图谱查询 -> 向量检索 -> 结果聚合的完整流程
"""
import re
import os
import json
import torch
import numpy as np
from typing import List, Dict, Tuple, Optional, Set
from dataclasses import dataclass
from collections import defaultdict
import logging

# from transformers import BertTokenizer
from sentence_transformers import SentenceTransformer
from pymilvus import connections, Collection
from py2neo import Graph
# from doctor_offline.ner_model.bilstm_crf import NER
# from doctor_offline.ner_model.evaluate import extract_decode
from doctor_offline.ner_model.ner_infer import entity_extract

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class Config:
    # Milvus配置
    MILVUS_HOST = "180.184.67.7"
    MILVUS_PORT = "19530"
    MILVUS_USER = ""
    MILVUS_PASSWORD = ""
    MILVUS_DB = "medical_term"
    COLLECTION_NAME = "medical_medtext_v2b"

    # Neo4j配置
    NEO4J_URI = "bolt://180.184.67.7:7687"
    NEO4J_USER = "neo4j"
    NEO4J_PASSWORD = "neo4j"  # 请填写实际密码

    # 模型配置
    NER_MODEL_PATH = "../doctor_offline/ner_model/model/BiLSTM-CRF-140.bin"
    NER_VOCAB_PATH = "doctor_offline/ner_model/model/ner_data/bilstm_crf_vocab_aidoc.txt"
    EMBED_MODEL = "moka-ai/m3e-base"

    # 检索配置
    SEARCH_TOPK = 10
    SECTION_THRESHOLD = 0.45
    SCORE_GAP_THRESHOLD = 0.05

    # Section分类
    STRUCTURED_SECTIONS = ["check", "recommand_drug", "common_drug", "do_eat",
                           "not_eat", "cure_department", "acompany", "cure_way"]
    TEXT_SECTIONS = ["desc", "cause", "prevent", "symptom"]
    ALL_SECTIONS = [
        "desc", "cause", "symptom",
        "check", "recommand_drug",
        "do_eat", "not_eat"
    ]


config = Config()


# ===================== 实体识别模块 =====================
class MedicalNER:
    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        """提取医疗实体"""
        try:
            logger.info(f"[NER] 开始识别: {text}")
            raw_ents = entity_extract(text)  # 调用NER模型
            logger.info(f"[NER] 原始输出: {raw_ents}")
            logger.info(f"[NER] 输出类型: {type(raw_ents)}")

            processed = self._postprocess(raw_ents)
            logger.info(f"[NER] 处理后: {processed}")
            return processed

        except Exception as e:
            logger.error(f"[NER] 识别失败: {e}")
            logger.error(f"[NER] 错误详情: ", exc_info=True)
            # 返回空结果而不是报错
            return {"disease": [], "symptom": []}

    @staticmethod
    def _postprocess(entities) -> Dict[str, List[str]]:
        """
        处理NER输出，支持多种格式：
        1. 字典格式: {'DIS': ['感冒'], 'SYM': ['头痛']}
        2. 列表格式: ['DIS:感冒', 'SYM:头痛']
        3. 纯文本列表: ['感冒', '头痛']
        """
        result = {"disease": [], "symptom": []}

        # 情况1: 输入是字典格式
        if isinstance(entities, dict):
            # 处理疾病
            disease_keys = ['DIS', 'DISEASE', 'Disease', 'disease', '疾病']
            for key in disease_keys:
                if key in entities and entities[key]:
                    if isinstance(entities[key], list):
                        result["disease"].extend(entities[key])
                    else:
                        result["disease"].append(str(entities[key]))

            # 处理症状
            symptom_keys = ['SYM', 'SYMPTOM', 'Symptom', 'symptom', '症状']
            for key in symptom_keys:
                if key in entities and entities[key]:
                    if isinstance(entities[key], list):
                        result["symptom"].extend(entities[key])
                    else:
                        result["symptom"].append(str(entities[key]))

            # 处理其他可能的键
            check_keys = ['CHECK', 'Check', 'check', '检查']
            drug_keys = ['DRUG', 'Drug', 'drug', '药物']

            if any(key in entities for key in check_keys):
                result["check"] = []
                for key in check_keys:
                    if key in entities and entities[key]:
                        if isinstance(entities[key], list):
                            result["check"].extend(entities[key])

            if any(key in entities for key in drug_keys):
                result["drug"] = []
                for key in drug_keys:
                    if key in entities and entities[key]:
                        if isinstance(entities[key], list):
                            result["drug"].extend(entities[key])

        # 情况2: 输入是列表格式
        elif isinstance(entities, list):
            for e in entities:
                s = str(e).strip()
                if not s:
                    continue

                # 兼容 "类型:内容" / "类型：内容" / "类型-内容"
                m = re.match(r'^\s*([A-Za-z\u4e00-\u9fa5]+)\s*[:：-]\s*(.+)$', s)
                if m:
                    typ = m.group(1).upper()  # 统一转大写
                    val = m.group(2).strip()
                else:
                    # 没有类型前缀时，暂做症状兜底
                    typ, val = '', s

                if typ in ('DIS', 'DISEASE', '疾病'):
                    result["disease"].append(val)
                elif typ in ('SYM', 'SYMPTOM', '症状'):
                    result["symptom"].append(val)
                elif typ in ('CHECK', '检查'):
                    if "check" not in result:
                        result["check"] = []
                    result["check"].append(val)
                elif typ in ('DRUG', '药物'):
                    if "drug" not in result:
                        result["drug"] = []
                    result["drug"].append(val)
                else:
                    # 若模型未标类型，按症状兜底
                    result["symptom"].append(val)

        # 情况3: 其他格式，尝试转换
        else:
            logger.warning(f"Unexpected entity format: {type(entities)}, {entities}")
            result["symptom"].append(str(entities))

        # 去重并保持顺序
        for k in list(result.keys()):
            if result[k]:  # 只处理非空列表
                seen, dedup = set(), []
                for x in result[k]:
                    x_str = str(x).strip()
                    if x_str and x_str not in seen:
                        seen.add(x_str)
                        dedup.append(x_str)
                result[k] = dedup
            else:
                result[k] = []

        # 只返回有内容的字段
        result = {k: v for k, v in result.items() if v}

        # 确保至少有 disease 和 symptom 键
        if "disease" not in result:
            result["disease"] = []
        if "symptom" not in result:
            result["symptom"] = []

        logger.info(f"Processed entities: {result}")
        return result

# ===================== 知识图谱查询模块 =====================
class KnowledgeGraph:
    def __init__(self):
        try:
            self.graph = Graph(config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD))
            logger.info("Connected to Neo4j successfully")
        except Exception as e:
            logger.warning(f"Failed to connect to Neo4j: {e}. Will use fallback methods.")
            self.graph = None

    def query_disease_by_symptom(self, symptoms: List[str]) -> List[Dict]:
        """根据症状查询可能的疾病"""
        if not self.graph:
            return []

        diseases = []

        # 1. 精确匹配
        for symptom in symptoms:
            cypher = """
            MATCH (d:Disease)-[:HAS_SYMPTOM]->(s:Symptom)
            WHERE s.name = $symptom
            RETURN DISTINCT d.disease_id as disease_id, d.name as disease_name
            LIMIT 20
            """
            try:
                results = self.graph.run(cypher, symptom=symptom).data()
                diseases.extend(results)
            except:
                pass

        # 2. 模糊匹配（如果精确匹配结果太少）
        if len(diseases) < 5:
            for symptom in symptoms:
                cypher = """
                MATCH (d:Disease)-[:HAS_SYMPTOM]->(s:Symptom)
                WHERE s.name CONTAINS $symptom OR $symptom CONTAINS s.name
                RETURN DISTINCT d.disease_id as disease_id, d.name as disease_name
                LIMIT 10
                """
                try:
                    results = self.graph.run(cypher, symptom=symptom).data()
                    diseases.extend(results)
                except:
                    pass

        # 去重
        seen = set()
        unique_diseases = []
        for d in diseases:
            if d['disease_id'] not in seen:
                seen.add(d['disease_id'])
                unique_diseases.append(d)

        return unique_diseases

    def standardize_entity(self, entity: str, entity_type: str) -> List[str]:
        """标准化实体名称，返回可能的标准名称列表"""
        if not self.graph:
            return [entity]

        standardized = []

        if entity_type == "symptom":
            # 查询同义词
            cypher = """
            MATCH (s:Symptom)
            WHERE s.name = $entity OR s.alias CONTAINS $entity
            RETURN s.name as standard_name, s.alias as aliases
            """
        else:  # disease
            cypher = """
            MATCH (d:Disease)
            WHERE d.name = $entity OR d.alias CONTAINS $entity
            RETURN d.name as standard_name, d.alias as aliases
            """

        try:
            results = self.graph.run(cypher, entity=entity).data()
            for r in results:
                standardized.append(r['standard_name'])
                if r.get('aliases'):
                    standardized.extend(r['aliases'].split(','))
        except:
            pass

        return standardized if standardized else [entity]


# ===================== 向量检索模块 =====================
class VectorRetriever:
    def __init__(self):
        self._connect_milvus()
        self._load_encoder()

    def _connect_milvus(self):
        """连接Milvus"""
        connections.connect(
            alias="default",
            host=config.MILVUS_HOST,
            port=config.MILVUS_PORT,
            user=config.MILVUS_USER,
            password=config.MILVUS_PASSWORD,
            db_name=config.MILVUS_DB
        )
        self.collection = Collection(config.COLLECTION_NAME)
        self.collection.load()
        logger.info(f"Connected to Milvus collection: {config.COLLECTION_NAME}")

    def _load_encoder(self):
        """加载向量编码模型"""
        self.encoder = SentenceTransformer(config.EMBED_MODEL)
        logger.info(f"Loaded embedding model: {config.EMBED_MODEL}")

    def encode_query(self, text: str) -> np.ndarray:
        """编码查询文本"""
        return self.encoder.encode(text, normalize_embeddings=True).astype("float32")

    def search_by_section(self, query: str, section: str,
                          disease_ids: Optional[List[str]] = None,
                          limit: int = 10) -> Dict:
        """在指定section中搜索"""
        # 构建过滤条件
        expr = f'section == "{section}"'
        if disease_ids:
            names_str = ', '.join([f'"{did}"' for did in disease_ids])
            expr = f'{expr} and disease_name in [{names_str}]'
            # ids_str = ', '.join([f'"{did}"' for did in disease_ids])
            # expr = f'{expr} and disease_id in [{ids_str}]'

        # 向量编码
        query_vec = self.encode_query(query)

        # 搜索参数
        search_params = {
            "metric_type": "IP",
            "params": {"nprobe": 32}
        }

        # 执行搜索
        results = self.collection.search(
            data=[query_vec],
            anns_field="embedding",
            param=search_params,
            limit=limit,
            expr=expr,
            output_fields=["disease_id", "disease_name", "section",
                           "symptom_item", "check", "recommand_drug",
                           "common_drug", "do_eat", "not_eat", "desc",
                           "cause", "prevent", "cure_department", "cure_way",
                           "acompany"],
            consistency_level="Bounded"
        )

        return {
            "section": section,
            "results": results[0] if results else [],
            "top_score": results[0][0].score if results and len(results[0]) > 0 else 0
        }

    def route_sections(self, query: str, disease_ids: Optional[List[str]] = None) -> str:
        """判断查询应该路由到哪个section"""
        section_scores = {}

        # 对每个section进行检索
        for section in config.ALL_SECTIONS:
            result = self.search_by_section(query, section, disease_ids, limit=2)
            if result["results"]:
                top_score = result["results"][0].score
                section_scores[section] = top_score

                # 计算与第二名的差距
                if len(result["results"]) > 1:
                    second_score = result["results"][1].score
                    gap = top_score - second_score
                else:
                    gap = 1.0

                logger.info(f"Section: {section}, Score: {top_score:.3f}, Gap: {gap:.3f}")

        # 选择最佳section
        if not section_scores:
            return "desc"  # 默认返回desc

        best_section = max(section_scores.items(), key=lambda x: x[1])

        # 检查是否满足阈值
        if best_section[1] < config.SECTION_THRESHOLD:
            return "desc"  # 分数太低，返回默认

        return best_section[0]


# ===================== 结果聚合模块 =====================
class ResultAggregator:
    @staticmethod
    def aggregate_structured(results: List, field_name: str) -> List[str]:
        """聚合结构化字段"""
        aggregated = []
        seen = set()

        for hit in results:
            content = hit.entity.get(field_name, "")
            if not content:
                continue

            # 解析JSON格式
            try:
                items = json.loads(content)
                if isinstance(items, list):
                    for item in items:
                        if item not in seen:
                            seen.add(item)
                            aggregated.append(item)
            except:
                # 非JSON格式，直接添加
                if content not in seen:
                    seen.add(content)
                    aggregated.append(content)

        return aggregated

    @staticmethod
    def aggregate_text(results: List, field_name: str) -> List[Dict]:
        """聚合长文本字段"""
        texts = []
        for hit in results[:3]:  # 只取前3个
            content = hit.entity.get(field_name, "")
            if content:
                texts.append({
                    "disease_id": hit.entity.get("disease_id"),
                    "disease_name": hit.entity.get("disease_name"),
                    "content": content,
                    "score": hit.score
                })
        return texts


# ===================== 主系统类 =====================
class MedicalQASystem:
    def __init__(self):
        logger.info("Initializing Medical QA System...")
        self.ner = MedicalNER()
        self.kg = KnowledgeGraph()
        self.retriever = VectorRetriever()
        self.aggregator = ResultAggregator()
        logger.info("System initialized successfully")

    def process_query(self, query: str) -> Dict:
        """处理用户查询的主流程"""
        logger.info(f"Processing query: {query}")

        # 1. 实体识别
        entities = self.ner.extract_entities(query)
        logger.info(f"Extracted entities: {entities}")

        # 2. 获取疾病ID
        disease_ids = self._get_disease_ids(entities)
        logger.info(f"Disease IDs: {disease_ids}")

        # 3. Section路由
        target_section = self.retriever.route_sections(query, disease_ids)
        logger.info(f"Routed to section: {target_section}")

        # 4. 执行检索
        search_result = self.retriever.search_by_section(
            query, target_section, disease_ids, config.SEARCH_TOPK
        )

        # 5. 聚合结果
        final_result = self._aggregate_results(search_result, query)

        return {
            "query": query,
            "entities": entities,
            "disease_ids": disease_ids,
            "target_section": target_section,
            "results": final_result
        }

    def _get_disease_ids(self, entities: Dict) -> List[str]:
        """获取疾病ID列表"""
        disease_ids = []

        # 如果有疾病实体，直接查询ID
        if entities.get("disease"):
            # 这里简化处理，实际应该从数据库查询
            disease_ids.extend(entities["disease"])

        # 如果只有症状，通过知识图谱查询
        if entities.get("symptom") and not disease_ids:
            diseases = self.kg.query_disease_by_symptom(entities["symptom"])
            disease_ids = [d["disease_id"] for d in diseases[:10]]  # 限制数量

        return disease_ids

    def _aggregate_results(self, search_result: Dict, query: str) -> Dict:
        """根据section类型聚合结果"""
        section = search_result["section"]
        results = search_result["results"]

        if not results:
            return {"type": "empty", "message": "未找到相关信息"}

        # 判断查询意图
        query_type = self._infer_query_type(query)

        # 根据section和查询类型返回不同格式的结果
        if query_type == "check":
            items = self.aggregator.aggregate_structured(results, "check")
            return {
                "type": "list",
                "title": "建议检查项目",
                "items": items,
                "sources": self._get_sources(results)
            }
        elif query_type == "drug":
            items = self.aggregator.aggregate_structured(results, "recommand_drug")
            return {
                "type": "list",
                "title": "推荐药物",
                "items": items,
                "sources": self._get_sources(results)
            }
        elif query_type == "diet":
            do_eat = self.aggregator.aggregate_structured(results, "do_eat")
            not_eat = self.aggregator.aggregate_structured(results, "not_eat")
            return {
                "type": "diet",
                "title": "饮食建议",
                "do_eat": do_eat,
                "not_eat": not_eat,
                "sources": self._get_sources(results)
            }
        elif section in ["desc", "cause", "prevent"]:
            texts = self.aggregator.aggregate_text(results, section)
            return {
                "type": "text",
                "title": self._get_section_title(section),
                "content": texts
            }
        else:
            # 默认返回症状相关信息
            items = []
            for hit in results:
                if hit.entity.get("symptom_item"):
                    items.append({
                        "symptom": hit.entity.get("symptom_item"),
                        "disease": hit.entity.get("disease_name"),
                        "score": hit.score
                    })
            return {
                "type": "symptoms",
                "title": "相关症状",
                "items": items
            }

    def _infer_query_type(self, query: str) -> str:
        """推断查询类型"""
        check_keywords = ["检查", "检验", "化验", "体检", "诊断"]
        drug_keywords = ["药", "吃什么", "用什么", "服用", "治疗"]
        diet_keywords = ["吃", "饮食", "忌口", "不能吃", "食物"]

        for kw in check_keywords:
            if kw in query:
                return "check"
        for kw in drug_keywords:
            if kw in query:
                return "drug"
        for kw in diet_keywords:
            if kw in query:
                return "diet"

        return "general"

    def _get_section_title(self, section: str) -> str:
        """获取section的中文标题"""
        titles = {
            "desc": "疾病描述",
            "cause": "病因分析",
            "prevent": "预防措施",
            "symptom": "症状表现"
        }
        return titles.get(section, section)

    def _get_sources(self, results: List) -> List[str]:
        """获取来源疾病列表"""
        sources = []
        seen = set()
        for hit in results[:5]:
            disease = hit.entity.get("disease_name")
            if disease and disease not in seen:
                seen.add(disease)
                sources.append(disease)
        return sources


# ===================== 使用示例 =====================
def main():
    # 初始化系统
    system = MedicalQASystem()

    # 测试查询
    test_queries = [
        "我胸痛应该检查什么项目",
        "感冒发烧吃什么药",
        "腹痛不能吃什么食物",
        "糖尿病的病因是什么",
        "如何预防高血压"
    ]

    for query in test_queries:
        print("\n" + "=" * 50)
        result = system.process_query(query)
        print(f"查询: {query}")
        print(f"识别实体: {result['entities']}")
        print(f"目标Section: {result['target_section']}")
        print(f"结果类型: {result['results']['type']}")

        if result['results']['type'] == 'list':
            print(f"{result['results']['title']}:")
            for item in result['results']['items'][:5]:
                print(f"  - {item}")
        elif result['results']['type'] == 'text':
            print(f"{result['results']['title']}:")
            for text in result['results']['content']:
                print(f"  [{text['disease_name']}] {text['content'][:100]}...")


if __name__ == "__main__":
    main()