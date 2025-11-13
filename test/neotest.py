# from py2neo import Graph
#
# try:
#     graph = Graph("bolt://180.184.67.7:7687", auth=("neo4j", "neo4j"))
#     print("连接成功!")
#     result = graph.run("MATCH (n) RETURN count(n) as count LIMIT 1").data()
#     print(f"节点数: {result}")
# except Exception as e:
#     print(f"连接失败: {e}")
from neo4j import GraphDatabase

AUTH = ("neo4j", "12345678")
URIS = [
    "neo4j://180.184.67.7:7687",      # 自动协商
    "bolt://180.184.67.7:7687",       # 明文
    "neo4j+ssc://180.184.67.7:7687",  # TLS，自签名证书
    "neo4j+s://180.184.67.7:7687",    # TLS，可信CA
]

for uri in URIS:
    try:
        print("Trying:", uri)
        driver = GraphDatabase.driver(uri, auth=AUTH, connection_timeout=8)
        with driver.session() as s:
            c = s.run("MATCH (n) RETURN count(n) AS c").single()["c"]
            print(f"[OK] {uri} -> count(n)={c}")
        driver.close()
        break
    except Exception as e:
        print(f"[FAIL] {uri} -> {e}")
