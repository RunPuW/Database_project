"""
    TODO:
    1. 如果有疾病实体 → 标准化疾病名称
    2. 如果只有症状 → 通过知识图谱推理疾病 → 标准化疾病名称
"""
import re,json,torch,logging
import numpy as np
from typing import List, Dict, Tuple, Optional, Set
from dataclasses import dataclass
from collections import defaultdict
import ahocorasick

from sentence_transformers import SentenceTransformer
from pymilvus import connections, Collection
from py2neo import Graph
from doctor_offline.ner_model.ner_infer import entity_extract

# 日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class Config:
    # Milvus
    MILVUS_HOST = "180.184.67.7"
    MILVUS_PORT = "19530"
    MILVUS_USER = ""
    MILVUS_PASSWORD = ""
    MILVUS_DB = "medical_term"
    COLLECTION_NAME = "medical_medtext_v2b"

    # Neo4j配置
    NEO4J_URI = "bolt://180.184.67.7:7687"
    NEO4J_USER = "neo4j"
    NEO4J_PASSWORD = "12345678"

    # 模型配置
    NER_MODEL_PATH = "doctor_offline/ner_model/model/BiLSTM-CRF-140.bin"
    NER_VOCAB_PATH = "doctor_offline/ner_model/model/ner_data/bilstm_crf_vocab_aidoc.txt"
    EMBED_MODEL = "moka-ai/m3e-base"

    # 检索配置
    SEARCH_TOPK = 10
    SECTION_THRESHOLD = 0.45
    SCORE_GAP_THRESHOLD = 0.05

    # 疾病过滤
    USE_DISEASE_FILTER = True

    # 标准化配置
    MAX_STANDARDIZED_NAMES = 20
    ENABLE_FUZZY_MATCH = True  # 标准化失败，是否启用模糊匹配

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
        """处理NER输出，支持多种格式"""
        result = {"disease": [], "symptom": []}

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

        elif isinstance(entities, list):
            for e in entities:
                s = str(e).strip()
                if not s:
                    continue

                m = re.match(r'^\s*([A-Za-z\u4e00-\u9fa5]+)\s*[:：-]\s*(.+)$', s)
                if m:
                    typ = m.group(1).upper()
                    val = m.group(2).strip()
                else:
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
                    result["symptom"].append(val)

        else:
            logger.warning(f"Unexpected entity format: {type(entities)}, {entities}")
            result["symptom"].append(str(entities))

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
            else:
                result[k] = []

        result = {k: v for k, v in result.items() if v}

        if "disease" not in result:
            result["disease"] = []
        if "symptom" not in result:
            result["symptom"] = []

        return result


# ===================== 知识图谱查询模块=====================
class KnowledgeGraph:
    def __init__(self):
        try:
            self.graph = Graph(config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD))
            logger.info("[KG] Connected to Neo4j successfully")
            self._test_connection()
        except Exception as e:
            logger.warning(f"[KG] Failed to connect to Neo4j: {e}. Will use fallback methods.")
            self.graph = None

    def _test_connection(self):
        """测试连接并打印图谱统计信息"""
        if not self.graph:
            return

        try:
            # 测试疾病节点数量
            disease_count = self.graph.run("MATCH (d:Disease) RETURN count(d) as count").data()
            symptom_count = self.graph.run("MATCH (s:Symptom) RETURN count(s) as count").data()

            logger.info(f"[KG] 图谱中疾病节点数: {disease_count[0]['count'] if disease_count else 0}")
            logger.info(f"[KG] 图谱中症状节点数: {symptom_count[0]['count'] if symptom_count else 0}")
        except Exception as e:
            logger.warning(f"[KG] 测试连接失败: {e}")

    def query_disease_by_symptom(self, symptoms: List[str]) -> List[Dict]:

        if not self.graph:
            logger.warning("[KG] Neo4j未连接，无法进行症状推理")
            return []

        diseases = []
        disease_scores = defaultdict(int)  # 统计每个疾病被多少个症状支持

        # 1. 精确匹配症状
        for symptom in symptoms:
            cypher = """
            MATCH (d:Disease)-[:HAS_SYMPTOM]->(s:Symptom)
            WHERE s.name = $symptom
            RETURN DISTINCT d.disease_id as disease_id, d.name as disease_name
            LIMIT 20
            """
            try:
                results = self.graph.run(cypher, symptom=symptom).data()
                logger.info(f"[KG] 症状'{symptom}'精确匹配到{len(results)}个疾病")

                for r in results:
                    disease_scores[r['disease_id']] += 1
                    diseases.append(r)
            except Exception as e:
                logger.error(f"[KG] 查询症状'{symptom}'失败: {e}")

        # 2. 模糊匹配症状（如果精确匹配结果太少）
        if len(diseases) < 5:
            logger.info("[KG] 精确匹配结果少于5个，尝试模糊匹配")
            for symptom in symptoms:
                cypher = """
                MATCH (d:Disease)-[:HAS_SYMPTOM]->(s:Symptom)
                WHERE s.name CONTAINS $symptom OR $symptom CONTAINS s.name
                RETURN DISTINCT d.disease_id as disease_id, d.name as disease_name
                LIMIT 10
                """
                try:
                    results = self.graph.run(cypher, symptom=symptom).data()
                    logger.info(f"[KG] 症状'{symptom}'模糊匹配到{len(results)}个疾病")

                    for r in results:
                        disease_scores[r['disease_id']] += 0.5  # 模糊匹配权重低一些
                        diseases.append(r)
                except Exception as e:
                    logger.error(f"[KG] 模糊查询症状'{symptom}'失败: {e}")

        # 去重并计算置信度
        seen = {}
        for d in diseases:
            did = d['disease_id']
            if did not in seen:
                # 置信度 = 匹配的症状数 / 总症状数
                confidence = disease_scores[did] / len(symptoms) if symptoms else 0
                seen[did] = {
                    'disease_id': did,
                    'disease_name': d['disease_name'],
                    'confidence': confidence,
                    'matched_symptoms': disease_scores[did]
                }

        # 按置信度排序
        unique_diseases = sorted(seen.values(), key=lambda x: x['confidence'], reverse=True)

        logger.info(f"[KG] 症状推理完成，共找到{len(unique_diseases)}个候选疾病")
        if unique_diseases:
            top3_info = [f"{d['disease_name']}({d['confidence']:.2f})" for d in unique_diseases[:3]]
            logger.info(f"[KG] Top 3疾病: {top3_info}")

        return unique_diseases

    def standardize_entity(self, entity: str, entity_type: str) -> List[str]:

        if not self.graph:
            logger.warning(f"[KG] Neo4j未连接，无法标准化'{entity}'")
            return [entity]

        standardized = set([entity])  # 始终包含原始名称

        try:
            if entity_type == "symptom":
                # 方案1：通过Symptom节点的name和alias属性
                cypher = """
                MATCH (s:Symptom)
                WHERE s.name = $entity OR s.name CONTAINS $entity 
                   OR s.alias CONTAINS $entity OR $entity CONTAINS s.name
                RETURN s.name as standard_name, s.alias as aliases
                LIMIT 10
                """

            elif entity_type == "disease":
                # 方案1：通过Disease节点的name和alias属性
                cypher = """
                MATCH (d:Disease)
                WHERE d.name = $entity OR d.name CONTAINS $entity
                   OR d.alias CONTAINS $entity OR $entity CONTAINS d.name
                RETURN d.name as standard_name, d.alias as aliases, 
                       d.disease_id as disease_id
                LIMIT 10
                """
            else:
                logger.warning(f"[KG] 不支持的实体类型: {entity_type}")
                return [entity]

            results = self.graph.run(cypher, entity=entity).data()

            logger.info(f"[KG] 标准化'{entity}'({entity_type})，找到{len(results)}个匹配")

            for r in results:
                # 添加标准名称
                if r.get('standard_name'):
                    standardized.add(r['standard_name'])

                # 添加别名（可能是逗号分隔的字符串）
                if r.get('aliases'):
                    aliases_str = r['aliases']
                    if isinstance(aliases_str, str):
                        # 处理多种分隔符
                        for sep in [',', '，', ';', '；', '|']:
                            if sep in aliases_str:
                                aliases = [a.strip() for a in aliases_str.split(sep)]
                                standardized.update(aliases)
                                break
                        else:
                            # 没有分隔符，直接添加
                            standardized.add(aliases_str.strip())

            # 方案2：如果有同义词关系，也查询一下
            if entity_type == "disease":
                synonym_cypher = """
                MATCH (d:Disease)-[:HAS_SYNONYM]->(syn)
                WHERE d.name = $entity OR d.name CONTAINS $entity
                RETURN syn.name as synonym_name
                LIMIT 20
                """
                try:
                    syn_results = self.graph.run(synonym_cypher, entity=entity).data()
                    for sr in syn_results:
                        if sr.get('synonym_name'):
                            standardized.add(sr['synonym_name'])
                except Exception as e:
                    logger.debug(f"[KG] 同义词查询失败（可能没有HAS_SYNONYM关系）: {e}")

        except Exception as e:
            logger.error(f"[KG] 标准化实体'{entity}'失败: {e}", exc_info=True)

        # 过滤空字符串并限制数量
        standardized = [s for s in standardized if s and s.strip()]
        standardized = standardized[:config.MAX_STANDARDIZED_NAMES]

        logger.info(
            f"[KG] '{entity}'标准化结果({len(standardized)}个): {standardized[:5]}{'...' if len(standardized) > 5 else ''}")

        return standardized if standardized else [entity]

    def get_disease_variations(self, disease_names: List[str]) -> List[str]:

        all_variations = set()

        for disease_name in disease_names:
            variations = self.standardize_entity(disease_name, "disease")
            all_variations.update(variations)

        result = list(all_variations)
        logger.info(f"[KG] {len(disease_names)}个疾病扩展为{len(result)}个变体名称")
        return result


class VectorRetriever:
    def __init__(self, kg: KnowledgeGraph):
        self.kg = kg
        self._connect_milvus()
        self._load_encoder()

    def _connect_milvus(self):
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
        logger.info(f"[Milvus] Connected to collection: {config.COLLECTION_NAME}")

    def _load_encoder(self):
        self.encoder = SentenceTransformer(config.EMBED_MODEL)
        logger.info(f"[Milvus] Loaded embedding model: {config.EMBED_MODEL}")

    def encode_query(self, text: str) -> np.ndarray:
        return self.encoder.encode(text, normalize_embeddings=True).astype("float32")

    def search_by_section(self, query: str, section: str,
                          disease_ids: Optional[List[str]] = None,
                          limit: int = 10,
                          use_filter: bool = True) -> Dict:

        structured_fields = ["check", "recommand_drug", "common_drug", "do_eat", "not_eat"]

        if section in structured_fields:
            # 结构化字段：不限制section，因为数据都在symptom等section中
            expr = ""
            logger.info(f"[检索] 结构化字段 '{section}'，不限制section")
        else:
            # 文本字段：按section过滤
            expr = f'section == "{section}"'
            logger.info(f"[检索] 文本字段 '{section}'，按section过滤")

        if use_filter and disease_ids and config.USE_DISEASE_FILTER:
            # 使用知识图谱标准化疾病名称
            standardized_names = self.kg.get_disease_variations(disease_ids)

            if standardized_names:
                # 生成疾病过滤条件
                if config.ENABLE_FUZZY_MATCH:
                    # 模糊匹配：disease_name like "%感冒%" or disease_name like "%流感%"
                    like_conditions = [f'disease_name like "%{name}%"' for name in standardized_names[:10]]
                    disease_filter = " or ".join(like_conditions)
                    logger.info(f"[检索] 使用模糊匹配，疾病数={len(standardized_names[:10])}")
                else:
                    # 精确匹配：disease_name in ["感冒", "流感", ...]
                    names_str = ', '.join([f'"{name}"' for name in standardized_names[:20]])
                    disease_filter = f'disease_name in [{names_str}]'
                    logger.info(f"[检索] 使用精确匹配，疾病数={len(standardized_names[:20])}")

                # 组合过滤条件
                if expr:
                    expr = f'{expr} and ({disease_filter})'
                else:
                    expr = f'({disease_filter})'

                logger.info(f"[检索] 过滤条件前10个疾病: {standardized_names[:10]}")
            else:
                logger.warning(f"[检索] 标准化后没有疾病名称，不使用疾病过滤")
        else:
            logger.info(
                f"[检索] 不使用疾病过滤 "
                f"(use_filter={use_filter}, has_disease_ids={bool(disease_ids)}, "
                f"config={config.USE_DISEASE_FILTER})"
            )

        # 向量编码
        query_vec = self.encode_query(query)

        # 搜索参数
        search_params = {
            "metric_type": "IP",
            "params": {"nprobe": 32}
        }

        try:
            # 有些记录该字段可能为空
            search_limit = limit * 3 if section in structured_fields else limit

            results = self.collection.search(
                data=[query_vec],
                anns_field="embedding",
                param=search_params,
                limit=search_limit,
                expr=expr if expr else None,  # expr为空字符串时传None
                output_fields=["disease_id", "disease_name", "section",
                               "symptom_item", "check", "recommand_drug",
                               "common_drug", "do_eat", "not_eat", "desc",
                               "cause","symptom", "prevent", "cure_department", "cure_way",
                               "acompany"],
                consistency_level="Bounded"
            )

            if section in structured_fields and results and results[0]:
                filtered_results = []

                for hit in results[0]:
                    field_value = hit.entity.get(section)

                    # 检查字段是否有有效内容
                    has_content = False

                    if field_value:
                        if isinstance(field_value, str):
                            # 字符串类型，尝试解析为JSON
                            try:
                                parsed = json.loads(field_value)
                                if isinstance(parsed, list) and len(parsed) > 0:
                                    has_content = True
                                elif isinstance(parsed, str) and parsed.strip() and parsed != "[]":
                                    has_content = True
                            except:
                                # JSON解析失败，检查是否非空字符串
                                if field_value.strip() and field_value not in ["[]", "{}", "null"]:
                                    has_content = True

                        elif isinstance(field_value, list):
                            # 列表类型，检查是否非空
                            if len(field_value) > 0:
                                has_content = True

                    if has_content:
                        filtered_results.append(hit)

                        # 达到目标数量就停止
                        if len(filtered_results) >= limit:
                            break

                logger.info(
                    f"[检索] 结构化字段过滤: "
                    f"原始{len(results[0])}条 → 有效{len(filtered_results)}条"
                )
                final_results = filtered_results
            else:
                # 文本字段直接使用
                final_results = results[0][:limit] if results and results[0] else []

            result_count = len(final_results)
            logger.info(f"[检索] Section={section}, 最终返回={result_count}条")

            if final_results:
                top3_diseases = [
                    final_results[i].entity.get('disease_name', 'N/A')
                    for i in range(min(3, len(final_results)))
                ]
                logger.info(f"[检索] Top3疾病: {top3_diseases}")

            return {
                "section": section,
                "results": final_results,
                "top_score": final_results[0].score if final_results else 0
            }

        except Exception as e:
            logger.error(f"[检索] 搜索失败: {e}", exc_info=True)
            return {
                "section": section,
                "results": [],
                "top_score": 0
            }

    # def route_sections(self, query: str) -> str:
    #
    #     # 关键词规则
    #     keyword_rules = {
    #         "not_eat": ["不能吃", "不可以吃", "忌吃", "禁忌", "不要吃", "少吃", "避免吃"],
    #         "do_eat": ["能吃", "可以吃", "吃什么好", "宜吃", "适合吃", "多吃"],
    #         "symptom": ["症状", "表现", "感觉", "反应", "特征", "有什么症状"],
    #         "cause": ["原因", "为什么", "怎么引起", "导致", "病因", "什么原因"],
    #         "check": ["检查", "化验", "诊断", "需要做", "要做什么", "做什么检查"],
    #         "recommand_drug": ["吃什么药", "用什么药", "药物", "吃药", "用药"],
    #         "desc": ["是什么", "介绍", "了解", "什么是", "定义"],
    #         "prevent": ["预防", "避免", "怎么防", "如何防", "预防措施"],
    #     }
    #
    #     strong_keywords = {
    #         "not_eat": ["不能吃", "忌吃", "禁忌"],
    #         "do_eat": ["能吃", "可以吃", "吃什么好", "宜吃"],
    #         "recommand_drug": ["吃什么药", "用什么药", "怎么治疗", "如何治疗"],  # 添加后2个
    #         "check": ["检查", "化验", "诊断"],
    #         "symptom": ["症状", "有什么症状"],
    #     }
    #
    #     for section, keywords in strong_keywords.items():
    #         for keyword in keywords:
    #             if keyword in query:
    #                 logger.info(f"[路由] 强关键词匹配: '{keyword}' → 直接路由到 {section}")
    #                 return section
    #
    #     # 加权逻辑
    #     weights = {
    #         "symptom": 1.0,
    #         "cause": 1.0,
    #         "desc": 1.0,
    #         "check": 1.0,
    #         "recommand_drug": 1.0,
    #         "do_eat": 1.0,
    #         "not_eat": 1.0,
    #         "prevent": 1.0,
    #     }
    #
    #     # 动态调整权重
    #     matched_sections = []
    #     for section, keywords in keyword_rules.items():
    #         for keyword in keywords:
    #             if keyword in query:
    #                 matched_sections.append(section)
    #
    #                 if keyword in ["不能吃", "忌吃", "禁忌"]:
    #                     weights["not_eat"] = 10.0  # 从3.0提升到10.0
    #                     weights["do_eat"] = 3.0
    #                 elif keyword in ["能吃", "可以吃", "吃什么好"]:
    #                     weights["do_eat"] = 10.0
    #                     weights["not_eat"] = 3.0
    #                 elif keyword in ["吃什么药", "用什么药"]:
    #                     weights["recommand_drug"] = 10.0
    #                 elif keyword in ["检查", "化验", "诊断"]:
    #                     weights["check"] = 8.0
    #                 elif keyword in ["症状", "表现"]:
    #                     weights["symptom"] = 8.0
    #                 elif keyword in ["原因", "为什么", "病因"]:
    #                     weights["cause"] = 8.0
    #                 elif keyword in ["预防", "怎么防"]:
    #                     weights["prevent"] = 8.0
    #                 elif keyword in ["是什么", "什么是", "定义"]:
    #                     weights["desc"] = 5.0
    #                 else:
    #                     weights[section] = max(weights.get(section, 1.0), 5.0)
    #
    #                 logger.info(f"[路由] 关键词匹配: '{keyword}' → {section}, 权重={weights[section]}")
    #                 break
    #
    #     if "not_eat" in matched_sections and "do_eat" not in matched_sections:
    #         weights["do_eat"] = 0.2
    #     elif "do_eat" in matched_sections and "not_eat" not in matched_sections:
    #         weights["not_eat"] = 0.2
    #
    #     # 执行向量检索并计算加权分数
    #     section_scores = {}
    #
    #     for section in config.ALL_SECTIONS:
    #         result = self.search_by_section(
    #             query=query,
    #             section=section,
    #             disease_ids=None,
    #             limit=2,
    #             use_filter=False
    #         )
    #
    #         if result["results"]:
    #             raw_score = result["results"][0].score
    #             weighted_score = raw_score * weights.get(section, 1.0)
    #             section_scores[section] = {
    #                 "raw": raw_score,
    #                 "weight": weights.get(section, 1.0),
    #                 "weighted": weighted_score
    #             }
    #
    #             logger.info(
    #                 f"[路由] {section}: 原始={raw_score:.4f}, "
    #                 f"权重={weights.get(section, 1.0):.2f}, "
    #                 f"加权={weighted_score:.4f}"
    #             )
    #
    #     if not section_scores:
    #         logger.warning("[路由] 未找到任何匹配结果，返回默认desc")
    #         return "desc"
    #
    #     # 得分最高的section
    #     best_section = max(section_scores.items(), key=lambda x: x[1]["weighted"])
    #
    #     logger.info(
    #         f"[路由] 最终选择: {best_section[0]}, "
    #         f"加权分数={best_section[1]['weighted']:.4f}, "
    #         f"原始分数={best_section[1]['raw']:.4f}, "
    #         f"权重={best_section[1]['weight']:.2f}"
    #     )
    #
    #     if best_section[1]["weighted"] < 0.3:
    #         logger.warning(f"[路由] 最高分数过低({best_section[1]['weighted']:.4f})，可能匹配不准确")
    #
    #     return best_section[0]
    def route_sections(self, query: str) -> str:
        """
        路由到最合适的section，使用AC自动机加速多模式匹配
        """

        keyword_rules = {
            "not_eat": ["不能吃", "不可以吃", "忌吃", "禁忌", "不要吃", "少吃", "避免吃"],
            "do_eat": ["能吃", "可以吃", "吃什么好", "宜吃", "适合吃", "多吃"],
            "symptom": ["症状", "表现", "感觉", "反应", "特征", "有什么症状"],
            "cause": ["原因", "为什么", "怎么引起", "导致", "病因", "什么原因"],
            "check": ["检查", "化验", "诊断", "需要做", "要做什么", "做什么检查"],
            "recommand_drug": ["吃什么药", "用什么药", "药物", "吃药", "用药"],
            "desc": ["是什么", "介绍", "了解", "什么是", "定义"],
            "prevent": ["预防", "避免", "怎么防", "如何防", "预防措施"],
        }

        strong_keywords = {
            "not_eat": ["不能吃", "忌吃", "禁忌"],
            "do_eat": ["能吃", "可以吃", "吃什么好", "宜吃"],
            "recommand_drug": ["吃什么药", "用什么药", "怎么治疗", "如何治疗"],
            "check": ["检查", "化验", "诊断"],
            "symptom": ["症状", "有什么症状"],
        }

        # 构建AC自动机
        automaton = ahocorasick.Automaton()

        # 添加所有关键词到自动机
        for section, keywords in keyword_rules.items():
            for kw in keywords:
                is_strong = kw in strong_keywords.get(section, [])
                automaton.add_word(kw, (section, kw, is_strong))

        automaton.make_automaton()

        # 使用AC自动机查找所有匹配
        raw_matches = []
        for end_pos, (section, kw, is_strong) in automaton.iter(query):
            start_pos = end_pos - len(kw) + 1
            raw_matches.append({
                "keyword": kw,
                "section": section,
                "is_strong": is_strong,
                "start": start_pos,
                "end": end_pos + 1,
                "length": len(kw)
            })

        # 处理"不可以吃"等负向前瞻情况
        filtered_matches = []
        for m in raw_matches:
            if m["keyword"] in ["可以吃", "能吃"]:
                # 检查前面是否有"不"
                if m["start"] > 0 and query[m["start"] - 1] == "不":
                    continue
            filtered_matches.append(m)

        # 去重叠，选最长匹配
        filtered_matches.sort(key=lambda x: (x["start"], -x["length"]))

        final_matches = []
        occupied = []

        for m in filtered_matches:
            conflict = False
            for occ_start, occ_end in occupied:
                if not (m["end"] <= occ_start or m["start"] >= occ_end):
                    conflict = True
                    break

            if not conflict:
                final_matches.append(m)
                occupied.append((m["start"], m["end"]))

        # 强关键词优先
        strong_hit = None
        for m in final_matches:
            if m["is_strong"]:
                if not strong_hit or m["length"] > strong_hit["length"]:
                    strong_hit = m

        if strong_hit:
            logger.info(f"[路由] 强关键词匹配: '{strong_hit['keyword']}' → {strong_hit['section']}")
            return strong_hit["section"]

        # 计算权重
        weights = {s: 1.0 for s in config.ALL_SECTIONS}
        matched_sections = set()

        for m in final_matches:
            section = m["section"]
            kw = m["keyword"]
            matched_sections.add(section)

            if kw in ["不能吃", "不可以吃", "忌吃", "禁忌"]:
                weights["not_eat"] = max(weights["not_eat"], 10.0)
                weights["do_eat"] = max(weights["do_eat"], 3.0)
            elif kw in ["能吃", "可以吃", "吃什么好", "宜吃"]:
                weights["do_eat"] = max(weights["do_eat"], 10.0)
                weights["not_eat"] = max(weights["not_eat"], 3.0)
            elif kw in ["吃什么药", "用什么药", "怎么治疗", "如何治疗"]:
                weights["recommand_drug"] = max(weights["recommand_drug"], 10.0)
            elif kw in ["检查", "化验", "诊断"]:
                weights["check"] = max(weights["check"], 8.0)
            elif kw in ["症状", "表现", "有什么症状"]:
                weights["symptom"] = max(weights["symptom"], 8.0)
            elif kw in ["原因", "为什么", "病因"]:
                weights["cause"] = max(weights["cause"], 8.0)
            elif kw in ["预防", "怎么防", "预防措施"]:
                weights["prevent"] = max(weights["prevent"], 8.0)
            elif kw in ["是什么", "什么是", "定义", "介绍"]:
                weights["desc"] = max(weights["desc"], 5.0)
            else:
                weights[section] = max(weights.get(section, 1.0), 5.0)

            logger.info(f"[路由] 关键词匹配: '{kw}' → {section}, 权重={weights[section]}")

        # 互斥抑制
        if "not_eat" in matched_sections and "do_eat" not in matched_sections:
            weights["do_eat"] = min(weights["do_eat"], 0.2)
        elif "do_eat" in matched_sections and "not_eat" not in matched_sections:
            weights["not_eat"] = min(weights["not_eat"], 0.2)

        # 向量检索
        section_scores = {}
        for section in config.ALL_SECTIONS:
            result = self.search_by_section(
                query=query,
                section=section,
                disease_ids=None,
                limit=2,
                use_filter=False
            )

            if result["results"]:
                raw_score = result["results"][0].score
                weighted_score = raw_score * weights.get(section, 1.0)
                section_scores[section] = {
                    "raw": raw_score,
                    "weight": weights.get(section, 1.0),
                    "weighted": weighted_score
                }

                logger.info(
                    f"[路由] {section}: 原始={raw_score:.4f}, "
                    f"权重={weights.get(section, 1.0):.2f}, "
                    f"加权={weighted_score:.4f}"
                )

        if not section_scores:
            logger.warning("[路由] 未找到任何匹配结果，返回默认desc")
            return "desc"

        best_section = max(section_scores.items(), key=lambda x: x[1]["weighted"])

        logger.info(
            f"[路由] 最终选择: {best_section[0]}, "
            f"加权分数={best_section[1]['weighted']:.4f}, "
            f"原始分数={best_section[1]['raw']:.4f}, "
            f"权重={best_section[1]['weight']:.2f}"
        )

        if best_section[1]["weighted"] < 0.3:
            logger.warning(f"[路由] 最高分数过低({best_section[1]['weighted']:.4f})，可能匹配不准确")

        return best_section[0]


class ResultAggregator:
    @staticmethod
    def aggregate_structured(results: List, field_name: str) -> List[str]:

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

        texts = []

        logger.info(f"[聚合] 开始聚合文本，field_name={field_name}, 结果数={len(results)}")

        for idx, hit in enumerate(results[:10]):
            content = None

            if field_name == "symptom":
                symptom_field = hit.entity.get("symptom")

                if symptom_field and isinstance(symptom_field, str):

                    if symptom_field.strip().startswith('['):
                        try:
                            symptom_list = json.loads(symptom_field)
                            if isinstance(symptom_list, list) and len(symptom_list) > 0:
                                # 格式化为可读文本
                                content = "、".join([str(s) for s in symptom_list[:20]])
                                if len(symptom_list) > 20:
                                    content += f"等（共{len(symptom_list)}种症状）"
                                logger.info(f"[聚合] ✓ symptom字段解析成功，共{len(symptom_list)}个症状")
                        except json.JSONDecodeError:
                            logger.warning(f"[聚合] symptom JSON解析失败")

                # 备选：symptom_item字段
                if not content:
                    symptom_item = hit.entity.get("symptom_item")
                    if symptom_item and isinstance(symptom_item, str):
                        if symptom_item.strip().startswith('['):
                            try:
                                symptom_list = json.loads(symptom_item)
                                if isinstance(symptom_list, list) and len(symptom_list) > 0:
                                    content = "、".join([str(s) for s in symptom_list[:20]])
                                    logger.info(f"[聚合] ✓ symptom_item解析成功")
                            except:
                                pass
                        elif isinstance(symptom_item, list):
                            content = "、".join([str(s) for s in symptom_item[:20]])

                # 如果还是没有，记录警告
                if not content:
                    logger.warning(f"[聚合] 第{idx + 1}条没有symptom数据，跳过")
                    continue

                logger.info(f"[聚合] 第{idx + 1}条: symptom_item=True, 最终内容长度={len(content)}")

            else:
                # 其他section正常获取
                content = hit.entity.get(field_name, "")
                logger.info(f"[聚合] 第{idx + 1}条: {field_name}={bool(content)}")

            # 添加到结果
            if content and str(content).strip():
                disease_name = hit.entity.get("disease_name", "未知疾病")
                texts.append({
                    "disease_id": hit.entity.get("disease_id"),
                    "disease_name": disease_name,
                    "content": str(content).strip(),
                    "score": float(hit.score) if hasattr(hit, 'score') else 0.0
                })
                logger.info(f"[聚合] 添加第{len(texts)}段: {disease_name}, 长度={len(str(content).strip())}")

                if len(texts) >= 5:
                    break

        logger.info(f"[聚合] aggregate_text完成，返回{len(texts)}段文本")
        return texts

class MedicalQASystem:
    def __init__(self):
        logger.info("=" * 60)
        logger.info("初始化医疗问答系统")
        logger.info("=" * 60)

        self.ner = MedicalNER()
        self.kg = KnowledgeGraph()
        self.retriever = VectorRetriever(self.kg)  # 注入知识图谱
        self.aggregator = ResultAggregator()

        logger.info("系统初始化完成")
        logger.info(
            f"配置: USE_DISEASE_FILTER={config.USE_DISEASE_FILTER}, ENABLE_FUZZY_MATCH={config.ENABLE_FUZZY_MATCH}")
        logger.info("=" * 60)

    def process_query(self, query: str) -> Dict:
        logger.info(f"\n{'=' * 60}")
        logger.info(f"开始处理查询: {query}")
        logger.info(f"{'=' * 60}")

        entities = self.ner.extract_entities(query)
        logger.info(f"[步骤1] 实体识别完成: {entities}")

        standardized_disease_names = self._get_standardized_disease_names(entities)
        logger.info(f"[步骤2] 标准化疾病名称({len(standardized_disease_names)}个): {standardized_disease_names[:10]}")

        target_section = self.retriever.route_sections(query)
        logger.info(f"[步骤3] Section路由完成: {target_section}")

        search_result = self.retriever.search_by_section(
            query,
            target_section,
            disease_ids=standardized_disease_names,
            limit=config.SEARCH_TOPK,
            use_filter=True
        )

        logger.info(f"[步骤4] 向量检索完成，结果数: {len(search_result['results'])}")

        if not search_result["results"]:
            logger.warning(f"[回退] 使用疾病过滤无结果，尝试不带过滤查询")
            search_result = self.retriever.search_by_section(
                query,
                target_section,
                disease_ids=None,
                limit=config.SEARCH_TOPK,
                use_filter=False
            )
            logger.info(f"[回退] 不带过滤检索完成，结果数: {len(search_result['results'])}")

        # 6. 聚合结果
        final_result = self._aggregate_results(search_result, query)
        logger.info(f"[步骤5] 结果聚合完成，类型: {final_result.get('type')}")

        return {
            "query": query,
            "entities": entities,
            "standardized_disease_names": standardized_disease_names,
            "target_section": target_section,
            "results": final_result
        }

    def _get_standardized_disease_names(self, entities: Dict) -> List[str]:

        all_disease_names = set()

        # 场景1：用户直接提到了疾病
        if entities.get("disease"):
            logger.info(f"[标准化] 场景1: 用户提到了疾病 {entities['disease']}")

            for disease in entities["disease"]:
                # 知识图谱标准化
                standardized = self.kg.standardize_entity(disease, "disease")
                all_disease_names.update(standardized)
                logger.info(f"[标准化] '{disease}' → {len(standardized)}个变体")

        # 场景2，只提到了症状，需要推理疾病
        if entities.get("symptom") and not entities.get("disease"):
            logger.info(f"[标准化] 场景2: 只有症状，需要推理疾病 {entities['symptom']}")

            # 使用知识图谱推理疾病
            inferred_diseases = self.kg.query_disease_by_symptom(entities["symptom"])

            if inferred_diseases:
                logger.info(f"[标准化] 症状推理出{len(inferred_diseases)}个候选疾病")

                # 取置信度高的前N个疾病
                top_diseases = inferred_diseases[:10]

                for disease_info in top_diseases:
                    disease_name = disease_info['disease_name']
                    confidence = disease_info.get('confidence', 0)

                    standardized = self.kg.standardize_entity(disease_name, "disease")
                    all_disease_names.update(standardized)

                    logger.info(
                        f"[标准化] 推理疾病'{disease_name}'(置信度{confidence:.2f}) → {len(standardized)}个变体")
            else:
                logger.warning("[标准化] 症状推理未找到候选疾病")

        # 场景3：既有疾病又有症状
        if entities.get("disease") and entities.get("symptom"):
            logger.info(f"[标准化] 场景3: 同时有疾病和症状，使用症状验证疾病")

            # 可以通过症状推理出的疾病与用户提到的疾病进行交叉验证
            # 这里简化处理，只使用用户明确提到的疾病
            pass

        result = list(all_disease_names)
        logger.info(f"[标准化] 最终得到{len(result)}个标准化疾病名称")

        return result

    def _aggregate_results(self, search_result: Dict, query: str) -> Dict:
        """根据向量检索的section类型聚合结果"""
        section = search_result["section"]
        results = search_result["results"]

        if not results:
            return {"type": "empty", "message": "未找到相关信息"}

        # 结构化字段
        if section in ["check", "recommand_drug", "common_drug"]:
            items = self._aggregate_structured_with_score(results, section)
            title_map = {
                "check": "建议检查项目",
                "recommand_drug": "推荐药物",
                "common_drug": "常用药物"
            }
            return {
                "type": "list",
                "title": title_map.get(section, section),
                "items": items,
                "sources": self._get_sources(results)
            }

        # 单独处理饮食逻辑（吃、不吃）
        elif section in ["do_eat", "not_eat"]:
            do_eat_items = self._aggregate_structured_with_score(results, "do_eat")
            not_eat_items = self._aggregate_structured_with_score(results, "not_eat")

            logger.info(f"[聚合] 饮食建议: 宜吃{len(do_eat_items)}项, 忌吃{len(not_eat_items)}项")

            return {
                "type": "diet",
                "title": "饮食建议",
                "do_eat": do_eat_items,
                "not_eat": not_eat_items,
                "sources": self._get_sources(results)
            }

        # 文本字段
        elif section in ["desc", "cause", "symptom", "prevent"]:
            texts = self.aggregator.aggregate_text(results, section)
            return {
                "type": "text",
                "title": self._get_section_title(section),
                "content": texts
            }

        else:
            return {
                "type": "general",
                "message": f"找到{len(results)}条相关结果",
                "section": section
            }

    def _aggregate_structured_with_score(self, results: List, field_name: str) -> List[Dict]:

        seen = {}

        for hit in results[:10]:
            content = hit.entity.get(field_name, "")
            if not content:
                continue

            score = float(hit.score)
            disease = hit.entity.get("disease_name", "")

            try:
                # 关键修复：正确解析JSON字符串
                if isinstance(content, str):
                    # 如果是JSON字符串，先解析
                    try:
                        items = json.loads(content)
                    except:
                        # 如果不是JSON，直接作为单个项
                        items = [content] if content.strip() else []
                elif isinstance(content, list):
                    items = content
                else:
                    items = [str(content)]

                # 遍历items，每个item作为一个独立项
                if isinstance(items, list):
                    for item in items:
                        # 确保item是字符串
                        item_str = str(item).strip()

                        if not item_str or item_str in ["null", "None", ""]:
                            continue

                        # 去重：保留得分最高的
                        if item_str not in seen or score > seen[item_str]["score"]:
                            seen[item_str] = {
                                "item": item_str,
                                "score": score,
                                "source": disease
                            }
                else:
                    # 如果不是列表，作为单个项处理
                    item_str = str(items).strip()
                    if item_str and item_str not in ["null", "None", ""]:
                        if item_str not in seen or score > seen[item_str]["score"]:
                            seen[item_str] = {
                                "item": item_str,
                                "score": score,
                                "source": disease
                            }

            except Exception as e:
                logger.error(f"[聚合] 解析字段 '{field_name}' 失败: {e}, content={content}")
                # 降级处理：直接作为字符串
                content_str = str(content).strip()
                if content_str and content_str not in ["[]", "{}", "null", "None"]:
                    if content_str not in seen or score > seen[content_str]["score"]:
                        seen[content_str] = {
                            "item": content_str,
                            "score": score,
                            "source": disease
                        }

        # 按分数排序
        aggregated = sorted(seen.values(), key=lambda x: x["score"], reverse=True)

        logger.info(f"[聚合] 字段 '{field_name}' 聚合完成，共 {len(aggregated)} 项")
        if aggregated:
            logger.info(f"[聚合] 前3项: {[item['item'] for item in aggregated[:3]]}")

        return aggregated

    def _get_section_title(self, section: str) -> str:

        titles = {
            "desc": "疾病描述",
            "cause": "病因分析",
            "prevent": "预防措施",
            "symptom": "症状表现"
        }
        return titles.get(section, section)

    def _get_sources(self, results: List) -> List[str]:

        sources = []
        seen = set()
        for hit in results[:5]:
            disease = hit.entity.get("disease_name")
            if disease and disease not in seen:
                seen.add(disease)
                sources.append(disease)
        return sources


# 示例
def main():
    system = MedicalQASystem()

    test_queries = [
        "感冒有什么症状",
        "我头痛发烧咳嗽，需要做什么检查",
        "糖尿病患者不能吃什么",
        "高血压吃什么药比较好",
    ]

    for query in test_queries:
        print("\n" + "=" * 80)
        result = system.process_query(query)

        print(f"查询: {query}")
        print(f"识别实体: {result['entities']}")
        print(f"标准化疾病({len(result['standardized_disease_names'])}个): {result['standardized_disease_names'][:5]}")
        print(f"目标Section: {result['target_section']}")
        print(f"结果类型: {result['results']['type']}")

        if result['results']['type'] == 'list':
            print(f"\n{result['results']['title']}:")
            for idx, item in enumerate(result['results']['items'][:5], 1):
                print(f"  {idx}. {item.get('item')} (来源:{item.get('source')}, 分数:{item.get('score'):.3f})")

        elif result['results']['type'] == 'text':
            print(f"\n{result['results']['title']}:")
            for text in result['results']['content']:
                print(f"  [{text['disease_name']}] {text['content'][:100]}...")

        elif result['results']['type'] == 'diet':
            print(f"\n{result['results']['title']}:")
            print("  宜吃:")
            for item in result['results']['do_eat'][:3]:
                print(f"    - {item.get('item')}")
            print("  忌吃:")
            for item in result['results']['not_eat'][:3]:
                print(f"    - {item.get('item')}")


if __name__ == "__main__":
    main()