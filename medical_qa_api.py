"""
TODO:
医疗问答系统 Web API
提供RESTful接口服务
"""
from flask import Flask, request, jsonify
from flask_cors import CORS
import logging
from datetime import datetime
import traceback
import sys

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('medical_qa_api.log', encoding='utf-8')
    ]
)

logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

qa_system = None
system_initialized = False
initialization_error = None


def initialize_system():
    global qa_system, system_initialized, initialization_error

    if system_initialized:
        return True

    try:
        logger.info("=" * 60)
        logger.info("拼命加载中...")
        logger.info("=" * 60)

        from medical_qa_system import MedicalQASystem
        qa_system = MedicalQASystem()

        system_initialized = True
        logger.info("成功！！")
        logger.info("=" * 60)
        return True

    except Exception as e:
        initialization_error = str(e)
        logger.error("=" * 60)
        logger.error(f"fucking error: {initialization_error}")
        logger.error(traceback.format_exc())
        logger.error("=" * 60)
        return False


def get_qa_system():

    global qa_system, system_initialized, initialization_error

    if not system_initialized:
        if not initialize_system():
            raise Exception(f"未初始化: {initialization_error}")

    return qa_system


def make_json_serializable(obj):
    if obj is None:
        return None
    elif isinstance(obj, (str, int, float, bool)):
        return obj
    elif isinstance(obj, dict):
        return {k: make_json_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [make_json_serializable(item) for item in obj]
    elif hasattr(obj, '__dict__'):
        return make_json_serializable(obj.__dict__)
    else:
        return str(obj)


@app.route('/', methods=['GET'])
def index():
    """根路径"""
    return jsonify({
        "service": "Medical QA System API",
        "version": "1.0.0",
        "status": "running",
        "initialized": system_initialized,
        "endpoints": {
            "health": "/health",
            "query": "/api/query",
            "entity_extract": "/api/entity_extract",
            "search": "/api/search",
            "symptom_to_disease": "/api/symptom_to_disease"
        }
    })


@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        "status": "healthy",
        "initialized": system_initialized,
        "timestamp": datetime.now().isoformat(),
        "service": "Medical QA System"
    })


@app.route('/api/initialize', methods=['POST'])
def initialize():
    try:
        if system_initialized:
            return jsonify({
                "success": True,
                "message": "系统已初始化"
            })

        if initialize_system():
            return jsonify({
                "success": True,
                "message": "系统初始化成功"
            })
        else:
            return jsonify({
                "success": False,
                "error": initialization_error
            }), 500

    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@app.route('/api/query', methods=['POST', 'OPTIONS'])
def process_query():

    if request.method == 'OPTIONS':
        return '', 204

    try:
        # 记录请求
        logger.info("-" * 60)
        logger.info("新的请求")

        # 获取请求数据
        data = request.get_json()
        if not data or 'query' not in data:
            logger.warning("缺少 query 参数")
            return jsonify({
                "success": False,
                "error": "缺少 'query' 参数"
            }), 400

        query = data['query']
        logger.info(f"查询内容: {query}")

        # 可选参数
        max_diseases = data.get('max_diseases', 20)

        # 检查系统是否初始化
        if not system_initialized:
            logger.info("系统尚未初始化，开始初始化...")
            if not initialize_system():
                return jsonify({
                    "success": False,
                    "error": f"系统初始化失败: {initialization_error}"
                }), 500

        # 获取系统实例并处理查询
        logger.info("开始...")
        system = get_qa_system()
        result = system.process_query(query)

        logger.info("完成")

        entities = result.get('entities', {})
        standardized_diseases = result.get('standardized_disease_names', [])
        target_section = result.get('target_section', '')
        results = result.get('results', {})

        logger.info(f"识别实体: {entities}")
        logger.info(f"标准化疾病({len(standardized_diseases)}个): {standardized_diseases[:5]}")
        logger.info(f"目标章节: {target_section}")
        logger.info(f"结果类型: {results.get('type', 'unknown')}")

        # ⭐ 修复：格式化结果前先打印原始数据
        logger.info(f"[DEBUG] results原始数据类型: {type(results)}")
        logger.info(f"[DEBUG] results keys: {results.keys() if isinstance(results, dict) else 'N/A'}")
        if results.get('type') == 'text':
            logger.info(f"[DEBUG] content长度: {len(results.get('content', []))}")
            if results.get('content'):
                logger.info(f"[DEBUG] 第一条content: {results['content'][0] if results['content'] else 'empty'}")

        # 格式化结果
        formatted_results = format_results(results)

        # 构建响应
        response = {
            "success": True,
            "query": query,
            "entities": entities,
            "standardized_disease_names": standardized_diseases[:max_diseases],
            "target_section": target_section,
            "results": formatted_results,
            "timestamp": datetime.now().isoformat()
        }

        # 确保可序列化
        response = make_json_serializable(response)

        logger.info(f"返回结果类型: {formatted_results.get('type', 'unknown')}")
        logger.info(f"返回疾病数: {len(standardized_diseases[:max_diseases])}")

        if formatted_results.get('type') == 'text':
            content_count = len(formatted_results.get('content', []))
            logger.info(f"返回文本段落数: {content_count}")
            if content_count == 0:
                logger.warning(" fuck! content is empty")

        logger.info("-" * 60)

        return jsonify(response)

    except Exception as e:
        logger.error("=" * 60)
        logger.error(f"查询处理出错: {str(e)}")
        logger.error(traceback.format_exc())
        logger.error("=" * 60)

        return jsonify({
            "success": False,
            "error": f"查询处理失败: {str(e)}",
            "detail": traceback.format_exc() if app.debug else None
        }), 500


@app.route('/api/entity_extract', methods=['POST'])
def extract_entities():

    try:
        data = request.get_json()
        if not data or 'text' not in data:
            return jsonify({
                "success": False,
                "error": "缺少 'text' 参数"
            }), 400

        text = data['text']
        logger.info(f"实体识别请求: {text}")

        system = get_qa_system()
        entities = system.ner.extract_entities(text)

        return jsonify({
            "success": True,
            "text": text,
            "entities": entities,
            "timestamp": datetime.now().isoformat()
        })

    except Exception as e:
        logger.error(f"实体识别失败: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@app.route('/api/search', methods=['POST'])
def vector_search():
    try:
        data = request.get_json()
        query = data.get('query')
        section = data.get('section', 'symptom')
        disease_ids = data.get('disease_ids', [])
        limit = data.get('limit', 10)

        if not query:
            return jsonify({
                "success": False,
                "error": "缺少 'query' 参数"
            }), 400

        logger.info(f"向量搜索: query={query}, section={section}")

        system = get_qa_system()
        search_result = system.retriever.search_by_section(
            query, section, disease_ids, limit
        )

        # 格式化搜索结果
        formatted_results = []
        for hit in search_result.get('results', []):
            formatted_results.append({
                "score": float(hit.score) if hasattr(hit, 'score') else 0.0,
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
        logger.error(f"向量搜索失败: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@app.route('/api/symptom_to_disease', methods=['POST'])
def symptom_to_disease():
    try:
        data = request.get_json()
        symptoms = data.get('symptoms', [])

        if not symptoms:
            return jsonify({
                "success": False,
                "error": "缺少 'symptoms' 参数"
            }), 400

        logger.info(f"症状查询: {symptoms}")

        system = get_qa_system()
        diseases = system.kg.query_disease_by_symptom(symptoms)

        return jsonify({
            "success": True,
            "symptoms": symptoms,
            "diseases": diseases[:20],
            "timestamp": datetime.now().isoformat()
        })

    except Exception as e:
        logger.error(f"症状查询失败: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


def format_results(results: dict) -> dict:

    if not results:
        logger.warning("[格式化] 结果为空")
        return {
            "type": "empty",
            "message": "未找到相关结果"
        }

    result_type = results.get("type", "unknown")
    logger.info(f"[格式化] 开始格式化结果，类型={result_type}")

    formatted = {
        "type": result_type,
        "title": results.get("title", "")
    }

    try:
        if result_type == "list":
            items = results.get("items", [])
            logger.info(f"[格式化] list类型，原始items数={len(items)}")

            formatted["items"] = items[:10]
            formatted["sources"] = results.get("sources", [])
            logger.info(f"[格式化] list处理完成，返回{len(formatted['items'])}项")

        elif result_type == "diet":
            do_eat = results.get("do_eat", [])
            not_eat = results.get("not_eat", [])
            logger.info(f"[格式化] diet类型，宜吃{len(do_eat)}项，忌吃{len(not_eat)}项")


            formatted["do_eat"] = [item["item"] if isinstance(item, dict) else str(item) for item in do_eat[:10]]
            formatted["not_eat"] = [item["item"] if isinstance(item, dict) else str(item) for item in not_eat[:10]]
            formatted["sources"] = results.get("sources", [])

            logger.info(f"[格式化] diet处理完成，宜吃前3项: {formatted['do_eat'][:3]}")
            logger.info(f"[格式化] diet处理完成，忌吃前3项: {formatted['not_eat'][:3]}")

        elif result_type == "text":
            content_list = results.get("content", [])
            logger.info(f"[格式化] text类型，原始content数={len(content_list)}")

            if not content_list:
                logger.warning("content is empty")
                formatted["content"] = []
            else:
                formatted["content"] = []
                for idx, text_item in enumerate(content_list[:5]):
                    formatted_item = {
                        "disease_id": str(text_item.get("disease_id", "")),
                        "disease_name": str(text_item.get("disease_name", "")),
                        "content": str(text_item.get("content", ""))[:500],
                        "score": float(text_item.get("score", 0))
                    }
                    formatted["content"].append(formatted_item)

                logger.info(f"[格式化] 处理完成，返回{len(formatted['content'])}段")

        elif result_type == "symptoms":
            items = results.get("items", [])
            logger.info(f"[格式化] symptoms类型，共{len(items)}项")
            formatted["items"] = []
            for item in items[:10]:
                formatted["items"].append({
                    "symptom": str(item.get("symptom", "")),
                    "disease": str(item.get("disease", "")),
                    "score": float(item.get("score", 0))
                })

        elif result_type == "empty":
            formatted["message"] = results.get("message", "未找到相关信息")
            logger.info("[格式化] 空结果")

        else:
            formatted["message"] = results.get("message", "查询完成")
            logger.warning(f"[格式化] 未知类型: {result_type}")

        logger.info("[格式化] 格式化完成")
        return formatted

    except Exception as e:
        logger.error(f"[格式化] 格式化失败: {e}")
        logger.error(traceback.format_exc())
        return {
            "type": "error",
            "message": f"结果格式化失败: {str(e)}"
        }

def get_relevant_content(entity: dict, section: str) -> str:

    content_map = {
        "symptom": "symptom_item",
        "desc": "desc",
        "cause": "cause",
        "prevent": "prevent",
        "check": "check",
        "recommand_drug": "recommand_drug",
        "common_drug": "common_drug",
        "do_eat": "do_eat",
        "not_eat": "not_eat"
    }

    field = content_map.get(section, section)
    content = entity.get(field, "")

    if isinstance(content, str):
        return content[:200]
    return str(content)[:200]


@app.errorhandler(404)
def not_found(e):
    logger.warning(f"404 错误: {request.path}")
    return jsonify({
        "success": False,
        "error": "接口不存在",
        "path": request.path
    }), 404


@app.errorhandler(500)
def internal_error(e):
    logger.error(f"500 错误: {str(e)}")
    logger.error(traceback.format_exc())
    return jsonify({
        "success": False,
        "error": "服务器内部错误",
        "detail": str(e)
    }), 500


@app.errorhandler(Exception)
def handle_exception(e):
    logger.error(f"未捕获的异常: {str(e)}")
    logger.error(traceback.format_exc())
    return jsonify({
        "success": False,
        "error": str(e),
        "type": type(e).__name__
    }), 500


if __name__ == '__main__':
    logger.info("=" * 60)
    logger.info("启动医疗问答系统 API 服务")
    logger.info("=" * 60)
    logger.info(f"服务地址: http://0.0.0.0:5000")
    logger.info(f"健康检查: http://localhost:5000/health")
    logger.info(f"查询接口: http://localhost:5000/api/query")
    logger.info("=" * 60)
    logger.info("提示: 系统将在首次查询时自动初始化")
    logger.info("      首次查询可能需要较长时间，请耐心等待")
    logger.info("=" * 60)

    # 启动服务
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True,  # 调试时用True
        threaded=True
    )