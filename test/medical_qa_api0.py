# -*- coding: utf-8 -*-
"""
医疗问答系统 Web API
提供RESTful接口服务
"""
from flask import Flask, request, jsonify
from flask_cors import CORS
import logging
from datetime import datetime
import traceback

from medical_qa_system_v1 import MedicalQASystem, logger

app = Flask(__name__)
CORS(app)  # 允许跨域访问

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

# 全局系统实例
qa_system = None


def get_qa_system():
    """获取或初始化QA系统实例"""
    global qa_system
    if qa_system is None:
        logger.info("Initializing QA System...")
        qa_system = MedicalQASystem()
        logger.info("QA System initialized")
    return qa_system


@app.route('/health', methods=['GET'])
def health_check():
    """健康检查接口"""
    return jsonify({
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "service": "Medical QA System"
    })


@app.route('/api/query', methods=['POST'])
def process_query():
    """处理查询请求"""
    try:
        # 获取请求数据
        data = request.get_json()
        if not data or 'query' not in data:
            return jsonify({
                "success": False,
                "error": "Missing 'query' parameter"
            }), 400

        query = data['query']

        # 可选参数
        use_kg = data.get('use_kg', True)  # 是否使用知识图谱
        max_diseases = data.get('max_diseases', 10)  # 最大疾病数量

        # 获取系统实例并处理查询
        system = get_qa_system()
        result = system.process_query(query)

        # 格式化响应
        response = {
            "success": True,
            "query": query,
            "entities": result['entities'],
            "disease_ids": result['disease_ids'][:max_diseases],
            "target_section": result['target_section'],
            "results": format_results(result['results']),
            "timestamp": datetime.now().isoformat()
        }

        return jsonify(response)

    except Exception as e:
        logger.error(f"Error processing query: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@app.route('/api/entity_extract', methods=['POST'])
def extract_entities():
    """纯实体识别接口"""
    try:
        data = request.get_json()
        if not data or 'text' not in data:
            return jsonify({
                "success": False,
                "error": "Missing 'text' parameter"
            }), 400

        text = data['text']
        system = get_qa_system()
        entities = system.ner.extract_entities(text)

        return jsonify({
            "success": True,
            "text": text,
            "entities": entities,
            "timestamp": datetime.now().isoformat()
        })

    except Exception as e:
        logger.error(f"Error extracting entities: {str(e)}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@app.route('/api/search', methods=['POST'])
def vector_search():
    """向量搜索接口"""
    try:
        data = request.get_json()
        query = data.get('query')
        section = data.get('section', 'symptom')
        disease_ids = data.get('disease_ids', [])
        limit = data.get('limit', 10)

        if not query:
            return jsonify({
                "success": False,
                "error": "Missing 'query' parameter"
            }), 400

        system = get_qa_system()
        search_result = system.retriever.search_by_section(
            query, section, disease_ids, limit
        )

        # 格式化搜索结果
        formatted_results = []
        for hit in search_result['results']:
            formatted_results.append({
                "score": float(hit.score),
                "disease_id": hit.entity.get("disease_id"),
                "disease_name": hit.entity.get("disease_name"),
                "section": hit.entity.get("section"),
                "content": get_relevant_content(hit.entity, section)
            })

        return jsonify({
            "success": True,
            "query": query,
            "section": section,
            "results": formatted_results,
            "timestamp": datetime.now().isoformat()
        })

    except Exception as e:
        logger.error(f"Error in vector search: {str(e)}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@app.route('/api/symptom_to_disease', methods=['POST'])
def symptom_to_disease():
    """症状查询疾病接口"""
    try:
        data = request.get_json()
        symptoms = data.get('symptoms', [])

        if not symptoms:
            return jsonify({
                "success": False,
                "error": "Missing 'symptoms' parameter"
            }), 400

        system = get_qa_system()
        diseases = system.kg.query_disease_by_symptom(symptoms)

        return jsonify({
            "success": True,
            "symptoms": symptoms,
            "diseases": diseases[:20],  # 限制返回数量
            "timestamp": datetime.now().isoformat()
        })

    except Exception as e:
        logger.error(f"Error querying diseases: {str(e)}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


def format_results(results: dict) -> dict:
    """格式化结果以便JSON序列化"""
    formatted = {
        "type": results.get("type"),
        "title": results.get("title", "")
    }

    if results["type"] == "list":
        formatted["items"] = results.get("items", [])[:10]  # 限制返回数量
        formatted["sources"] = results.get("sources", [])

    elif results["type"] == "diet":
        formatted["do_eat"] = results.get("do_eat", [])[:10]
        formatted["not_eat"] = results.get("not_eat", [])[:10]
        formatted["sources"] = results.get("sources", [])

    elif results["type"] == "text":
        formatted["content"] = []
        for text in results.get("content", []):
            formatted["content"].append({
                "disease_id": text.get("disease_id"),
                "disease_name": text.get("disease_name"),
                "content": text.get("content", "")[:500],  # 限制文本长度
                "score": float(text.get("score", 0))
            })

    elif results["type"] == "symptoms":
        formatted["items"] = []
        for item in results.get("items", [])[:10]:
            formatted["items"].append({
                "symptom": item.get("symptom"),
                "disease": item.get("disease"),
                "score": float(item.get("score", 0))
            })

    else:
        formatted["message"] = results.get("message", "")

    return formatted


def get_relevant_content(entity: dict, section: str) -> str:
    """根据section获取相关内容"""
    if section == "symptom":
        return entity.get("symptom_item", "")
    elif section == "desc":
        return entity.get("desc", "")[:200]
    elif section == "cause":
        return entity.get("cause", "")[:200]
    else:
        # 返回对应字段的内容
        return entity.get(section, "")[:200]


@app.errorhandler(404)
def not_found(e):
    return jsonify({
        "success": False,
        "error": "Endpoint not found"
    }), 404


@app.errorhandler(500)
def internal_error(e):
    return jsonify({
        "success": False,
        "error": "Internal server error"
    }), 500


if __name__ == '__main__':
    # 启动服务
    app.run(
        host='0.0.0.0',  # 允许外部访问
        port=5000,
        debug=False,  # 生产环境设为False
        threaded=True  # 支持多线程
    )