# -*- coding: utf-8 -*-
"""
医疗智能问答系统 - ESE 增强版
核心改进:
1. 使用 AnglE ESE 压缩模型 (768 → 128维,速度提升6倍)
2. 保留知识图谱实体标准化和症状推理
3. 最小化修改,只更新向量检索模块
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

# ⭐ 尝试导入 AnglE,如果失败回退到 SentenceTransformer
try:
    from angle_emb import AnglE

    ANGLE_AVAILABLE = True
except ImportError:
    ANGLE_AVAILABLE = False
    from sentence_transformers import SentenceTransformer

from pymilvus import connections, Collection
from py2neo import Graph
from doctor_offline.ner_model.ner_infer import entity_extract

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class Config:
    # Milvus配置
    MILVUS_HOST = "180.184.67.7"
    MILVUS_PORT = "19530"
    MILVUS_USER = ""
    MILVUS_PASSWORD = ""
    MILVUS_DB = "medical_term"
    COLLECTION_NAME = "medical_medtext_ese"  # ⭐ ESE 集合

    # Neo4j配置
    NEO4J_URI = "bolt://180.184.67.7:7687"
    NEO4J_USER = "neo4j"
    NEO4J_PASSWORD = "12345678"

    # 模型配置
    NER_MODEL_PATH = "doctor_offline/ner_model/model/BiLSTM-CRF-140.bin"
    NER_VOCAB_PATH = "doctor_offline/ner_model/model/ner_data/bilstm_crf_vocab_aidoc.txt"

    # ⭐ AnglE ESE 模型配置
    USE_ANGLE_ESE = True and ANGLE_AVAILABLE
    ANGLE_MODEL_PATH = r"E:\Milvus\Milvus\ckpts\minilm-ese"
    ESE_EMBEDDING_SIZE = 128  # 压缩维度
    ESE_LAYER_INDEX = -1  # 使用最后一层

    # 回退配置
    FALLBACK_EMBED_MODEL = "moka-ai/m3e-base"

    # 检索配置
    SEARCH_TOPK = 10
    SECTION_THRESHOLD = 0.45
    SCORE_GAP_THRESHOLD = 0.05

    # 疾病过滤
    USE_DISEASE_FILTER = True
    MAX_STANDARDIZED_NAMES = 20
    ENABLE_FUZZY_MATCH = True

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


# ===================== 实体识别模块(保持不变) =====================
class MedicalNER:
    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        """提取医疗实体"""
        try:
            logger.info(f"[NER] 开始识别: {text}")
            raw_ents = entity_extract(text)
            logger.info(f"[NER] 原始输出: {raw_ents}")

            processed = self._postprocess(raw_ents)
            logger.info(f"[NER] 处理后: {processed}")
            return processed

        except Exception as e:
            logger.error(f"[NER] 识别失败: {e}", exc_info=True)
            return {"disease": [], "symptom": []}

    @staticmethod
    def _postprocess(entities) -> Dict[str, List[str]]:
        """处理NER输出"""
        result = {"disease": [], "symptom": []}

        if isinstance(entities, dict):
            disease_keys = ['DIS', 'DISEASE', 'Disease', 'disease', '疾病']
            for key in disease_keys:
                if key in entities and entities[key]:
                    if isinstance(entities[key], list):
                        result["disease"].extend(entities[key])
                    else:
                        result["disease"].append(str(entities[key]))

            symptom_keys = ['SYM', 'SYMPTOM', 'Symptom', 'symptom', '症状']
            for key in symptom_keys:
                if key in entities and entities[key]:
                    if isinstance(entities[key], list):
                        result["symptom"].extend(entities[key])
                    else:
                        result["symptom"].append(str(entities[key]))

        # 去重
        for k in list(result.keys()):
            if result[k]:
                seen, dedup = set(), []
                for x in result[k]:
                    x_str = str(x).strip()
                    if x_str and x_str not in seen:
                        seen.add(x_str)
                        dedup.append(x_str)
                result[k] = dedup

        if "disease" not in result:
            result["disease"] = []
        if "symptom" not in result:
            result["symptom"] = []

        return result


# ===================== 知识图谱查询模块(保持不变) =====================
class KnowledgeGraph:
    """知识图谱模块,代码完全复用"""

    def __init__(self):
        try:
            self.graph = Graph(config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD))
            logger.info("[KG] Connected to Neo4j successfully")
            self._test_connection()
        except Exception as e:
            logger.warning(f"[KG] Failed to connect to Neo4j: {e}")
            self.graph = None

    def _test_connection(self):
        if not self.graph:
            return
        try:
            disease_count = self.graph.run("MATCH (d:Disease) RETURN count(d) as count").data()
            symptom_count = self.graph.run("MATCH (s:Symptom) RETURN count(s) as count").data()
            logger.info(f"[KG] 疾病节点: {disease_count[0]['count'] if disease_count else 0}")
            logger.info(f"[KG] 症状节点: {symptom_count[0]['count'] if symptom_count else 0}")
        except Exception as e:
            logger.warning(f"[KG] 测试连接失败: {e}")

    def query_disease_by_symptom(self, symptoms: List[str]) -> List[Dict]:
        """根据症状查询可能的疾病"""
        if not self.graph:
            return []

        diseases = []
        disease_scores = defaultdict(int)

        for symptom in symptoms:
            cypher = """
            MATCH (d:Disease)-[:HAS_SYMPTOM]->(s:Symptom)
            WHERE s.name = $symptom
            RETURN DISTINCT d.disease_id as disease_id, d.name as disease_name
            LIMIT 20
            """
            try:
                results = self.graph.run(cypher, symptom=symptom).data()
                for r in results:
                    disease_scores[r['disease_id']] += 1
                    diseases.append(r)
            except Exception as e:
                logger.error(f"[KG] 查询症状'{symptom}'失败: {e}")

        seen = {}
        for d in diseases:
            did = d['disease_id']
            if did not in seen:
                confidence = disease_scores[did] / len(symptoms) if symptoms else 0
                seen[did] = {
                    'disease_id': did,
                    'disease_name': d['disease_name'],
                    'confidence': confidence
                }

        return sorted(seen.values(), key=lambda x: x['confidence'], reverse=True)

    def standardize_entity(self, entity: str, entity_type: str) -> List[str]:
        """标准化实体名称"""
        if not self.graph:
            return [entity]

        standardized = set([entity])

        try:
            if entity_type == "disease":
                cypher = """
                MATCH (d:Disease)
                WHERE d.name = $entity OR d.name CONTAINS $entity
                RETURN d.name as standard_name, d.alias as aliases
                LIMIT 10
                """
                results = self.graph.run(cypher, entity=entity).data()

                for r in results:
                    if r.get('standard_name'):
                        standardized.add(r['standard_name'])
                    if r.get('aliases'):
                        standardized.add(r['aliases'])

        except Exception as e:
            logger.error(f"[KG] 标准化失败: {e}")

        return list(standardized)[:config.MAX_STANDARDIZED_NAMES]

    def get_disease_variations(self, disease_names: List[str]) -> List[str]:
        """批量获取疾病变体"""
        all_variations = set()
        for disease_name in disease_names:
            variations = self.standardize_entity(disease_name, "disease")
            all_variations.update(variations)
        return list(all_variations)


# ===================== 向量检索模块(ESE 增强版) =====================
class VectorRetriever:
    def __init__(self, kg: KnowledgeGraph):
        self.kg = kg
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
        logger.info(f"[Milvus] Connected to: {config.COLLECTION_NAME}")

    def _load_encoder(self):
        """⭐ 加载 AnglE ESE 或回退模型"""
        device = "cuda" if torch.cuda.is_available() else "cpu"

        if config.USE_ANGLE_ESE and os.path.exists(config.ANGLE_MODEL_PATH):
            try:
                logger.info(f"[Model] Loading AnglE ESE: {config.ANGLE_MODEL_PATH}")
                self.encoder = AnglE.from_pretrained(
                    config.ANGLE_MODEL_PATH,
                    pooling_strategy='cls',
                    train_mode=False
                ).to(device)
                self.use_angle = True
                logger.info(f"[ESE] ✓ 压缩维度: {config.ESE_EMBEDDING_SIZE}")
            except Exception as e:
                logger.warning(f"[Model] AnglE 加载失败: {e}, 使用回退模型")
                self.encoder = SentenceTransformer(config.FALLBACK_EMBED_MODEL)
                self.use_angle = False
        else:
            logger.info(f"[Model] Using fallback: {config.FALLBACK_EMBED_MODEL}")
            self.encoder = SentenceTransformer(config.FALLBACK_EMBED_MODEL)
            self.use_angle = False

    def encode_query(self, text: str) -> np.ndarray:
        """⭐ ESE 编码"""
        if self.use_angle:
            encode_params = {
                "to_numpy": True,
                "normalize_embedding": True,
            }
            if config.ESE_EMBEDDING_SIZE:
                encode_params["embedding_size"] = config.ESE_EMBEDDING_SIZE
            if config.ESE_LAYER_INDEX != -1:
                encode_params["layer_index"] = config.ESE_LAYER_INDEX

            return self.encoder.encode([text], **encode_params)[0].astype("float32")
        else:
            return self.encoder.encode(text, normalize_embeddings=True).astype("float32")

    def search_by_section(self, query: str, section: str,
                          disease_ids: Optional[List[str]] = None,
                          limit: int = 10,
                          use_filter: bool = True) -> Dict:
        """在指定section中搜索(ESE 版本,代码复用)"""

        structured_fields = ["check", "recommand_drug", "common_drug", "do_eat", "not_eat"]

        if section in structured_fields:
            expr = ""
        else:
            expr = f'section == "{section}"'

        if use_filter and disease_ids and config.USE_DISEASE_FILTER:
            standardized_names = self.kg.get_disease_variations(disease_ids)

            if standardized_names:
                if config.ENABLE_FUZZY_MATCH:
                    like_conditions = [f'disease_name like "%{name}%"' for name in standardized_names[:10]]
                    disease_filter = " or ".join(like_conditions)
                else:
                    names_str = ', '.join([f'"{name}"' for name in standardized_names[:20]])
                    disease_filter = f'disease_name in [{names_str}]'

                if expr:
                    expr = f'{expr} and ({disease_filter})'
                else:
                    expr = f'({disease_filter})'

        # ⭐ ESE 向量编码
        query_vec = self.encode_query(query)

        search_params = {
            "metric_type": "IP",
            "params": {"nprobe": 32}
        }

        try:
            search_limit = limit * 3 if section in structured_fields else limit

            results = self.collection.search(
                data=[query_vec],
                anns_field="embedding",
                param=search_params,
                limit=search_limit,
                expr=expr if expr else None,
                output_fields=["disease_id", "disease_name", "section",
                               "symptom_item", "check", "recommand_drug",
                               "do_eat", "not_eat", "desc", "cause", "symptom"],
                consistency_level="Bounded"
            )

            if section in structured_fields and results and results[0]:
                filtered_results = []
                for hit in results[0]:
                    field_value = hit.entity.get(section)
                    if field_value and str(field_value).strip() not in ["[]", "{}", "null"]:
                        filtered_results.append(hit)
                        if len(filtered_results) >= limit:
                            break
                final_results = filtered_results
            else:
                final_results = results[0][:limit] if results and results[0] else []

            return {
                "section": section,
                "results": final_results,
                "top_score": final_results[0].score if final_results else 0
            }

        except Exception as e:
            logger.error(f"[检索] 失败: {e}", exc_info=True)
            return {"section": section, "results": [], "top_score": 0}

    def route_sections(self, query: str) -> str:
        """路由到最佳section(代码完全复用)"""
        keyword_rules = {
            "not_eat": ["不能吃", "不可以吃", "忌吃", "禁忌"],
            "do_eat": ["能吃", "可以吃", "吃什么好", "宜吃"],
            "symptom": ["症状", "表现"],
            "cause": ["原因", "为什么", "病因"],
            "check": ["检查", "化验"],
            "recommand_drug": ["吃什么药", "用什么药"],
        }

        # 强关键词直接路由
        for section, keywords in keyword_rules.items():
            for keyword in keywords:
                if keyword in query:
                    logger.info(f"[路由] 强关键词 '{keyword}' → {section}")
                    return section

        # 向量检索路由
        weights = {s: 1.0 for s in config.ALL_SECTIONS}
        section_scores = {}

        for section in config.ALL_SECTIONS:
            result = self.search_by_section(query, section, None, 2, False)
            if result["results"]:
                raw_score = result["results"][0].score
                weighted_score = raw_score * weights.get(section, 1.0)
                section_scores[section] = {
                    "raw": raw_score,
                    "weighted": weighted_score
                }

        if not section_scores:
            return "desc"

        best_section = max(section_scores.items(), key=lambda x: x[1]["weighted"])
        return best_section[0]


# ===================== 结果聚合模块(保持不变) =====================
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
            try:
                items = json.loads(content)
                if isinstance(items, list):
                    for item in items:
                        if item not in seen:
                            seen.add(item)
                            aggregated.append(item)
            except:
                if content not in seen:
                    seen.add(content)
                    aggregated.append(content)
        return aggregated

    @staticmethod
    def aggregate_text(results: List, field_name: str) -> List[Dict]:
        """聚合文本字段"""
        texts = []
        for idx, hit in enumerate(results[:10]):
            content = None

            if field_name == "symptom":
                symptom_field = hit.entity.get("symptom")
                if symptom_field and isinstance(symptom_field, str):
                    if symptom_field.strip().startswith('['):
                        try:
                            symptom_list = json.loads(symptom_field)
                            if isinstance(symptom_list, list) and len(symptom_list) > 0:
                                content = "、".join([str(s) for s in symptom_list[:20]])
                        except:
                            pass
            else:
                content = hit.entity.get(field_name, "")

            if content and str(content).strip():
                texts.append({
                    "disease_id": hit.entity.get("disease_id"),
                    "disease_name": hit.entity.get("disease_name", "未知疾病"),
                    "content": str(content).strip(),
                    "score": float(hit.score) if hasattr(hit, 'score') else 0.0
                })

                if len(texts) >= 5:
                    break

        return texts


# ===================== 主系统类(ESE 版本) =====================
class MedicalQASystem:
    """医疗问答系统 - ESE 增强版"""

    def __init__(self):
        logger.info("=" * 60)
        logger.info("初始化医疗问答系统(AnglE ESE 增强版)")
        logger.info("=" * 60)

        self.ner = MedicalNER()
        self.kg = KnowledgeGraph()
        self.retriever = VectorRetriever(self.kg)
        self.aggregator = ResultAggregator()

        logger.info("系统初始化完成")
        logger.info("=" * 60)

    def process_query(self, query: str) -> Dict:
        """处理用户查询"""
        logger.info(f"\n{'=' * 60}")
        logger.info(f"查询: {query}")

        # 1. 实体识别
        entities = self.ner.extract_entities(query)

        # 2. 标准化疾病名称
        standardized_disease_names = self._get_standardized_disease_names(entities)

        # 3. Section路由
        target_section = self.retriever.route_sections(query)

        # 4. 向量检索
        search_result = self.retriever.search_by_section(
            query,
            target_section,
            disease_ids=standardized_disease_names,
            limit=config.SEARCH_TOPK,
            use_filter=True
        )

        # 5. 回退
        if not search_result["results"]:
            search_result = self.retriever.search_by_section(
                query, target_section, None, config.SEARCH_TOPK, False
            )

        # 6. 聚合
        final_result = self._aggregate_results(search_result, query)

        return {
            "query": query,
            "entities": entities,
            "target_section": target_section,
            "results": final_result
        }

    def _get_standardized_disease_names(self, entities: Dict) -> List[str]:
        """获取标准化疾病名称"""
        all_disease_names = set()

        if entities.get("disease"):
            for disease in entities["disease"]:
                standardized = self.kg.standardize_entity(disease, "disease")
                all_disease_names.update(standardized)

        if entities.get("symptom") and not entities.get("disease"):
            inferred_diseases = self.kg.query_disease_by_symptom(entities["symptom"])
            for disease_info in inferred_diseases[:10]:
                standardized = self.kg.standardize_entity(disease_info['disease_name'], "disease")
                all_disease_names.update(standardized)

        return list(all_disease_names)

    def _aggregate_results(self, search_result: Dict, query: str) -> Dict:
        """聚合结果"""
        section = search_result["section"]
        results = search_result["results"]

        if not results:
            return {"type": "empty", "message": "未找到相关信息"}

        if section in ["check", "recommand_drug"]:
            items = self._aggregate_structured_with_score(results, section)
            title_map = {"check": "建议检查", "recommand_drug": "推荐药物"}
            return {
                "type": "list",
                "title": title_map.get(section),
                "items": items
            }

        elif section in ["do_eat", "not_eat"]:
            do_eat = self._aggregate_structured_with_score(results, "do_eat")
            not_eat = self._aggregate_structured_with_score(results, "not_eat")
            return {
                "type": "diet",
                "title": "饮食建议",
                "do_eat": do_eat,
                "not_eat": not_eat
            }

        elif section in ["desc", "cause", "symptom"]:
            texts = self.aggregator.aggregate_text(results, section)
            titles = {"desc": "疾病描述", "cause": "病因", "symptom": "症状"}
            return {
                "type": "text",
                "title": titles.get(section),
                "content": texts
            }

        return {"type": "general", "section": section}

    def _aggregate_structured_with_score(self, results: List, field_name: str) -> List[Dict]:
        """聚合结构化字段"""
        seen = {}
        for hit in results[:10]:
            content = hit.entity.get(field_name, "")
            if not content:
                continue

            score = float(hit.score)
            disease = hit.entity.get("disease_name", "")

            try:
                items = json.loads(content) if isinstance(content, str) else content
                if isinstance(items, list):
                    for item in items:
                        item_str = str(item).strip()
                        if item_str and item_str not in ["null", "None"]:
                            if item_str not in seen or score > seen[item_str]["score"]:
                                seen[item_str] = {
                                    "item": item_str,
                                    "score": score,
                                    "source": disease
                                }
            except:
                pass

        return sorted(seen.values(), key=lambda x: x["score"], reverse=True)


# ===================== 使用示例 =====================
def main():
    system = MedicalQASystem()

    test_queries = [
        "感冒有什么症状",
        "糖尿病患者不能吃什么",
        "高血压吃什么药比较好",
    ]

    for query in test_queries:
        print("\n" + "=" * 80)
        result = system.process_query(query)

        print(f"查询: {query}")
        print(f"Section: {result['target_section']}")
        print(f"结果类型: {result['results']['type']}")

        if result['results']['type'] == 'list':
            print(f"\n{result['results']['title']}:")
            for idx, item in enumerate(result['results']['items'][:5], 1):
                print(f"  {idx}. {item.get('item')}")

        elif result['results']['type'] == 'text':
            print(f"\n{result['results']['title']}:")
            for text in result['results']['content']:
                print(f"  [{text['disease_name']}] {text['content'][:100]}...")


if __name__ == "__main__":
    main()