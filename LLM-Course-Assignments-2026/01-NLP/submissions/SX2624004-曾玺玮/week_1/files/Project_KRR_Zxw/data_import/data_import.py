import os
import json
from pathlib import Path
from dotenv import load_dotenv
from py2neo import Graph
from tqdm import tqdm

load_dotenv(Path(__file__).resolve().parents[2] / '.env')


class import_db(object):
    '''知识图谱导入'''

    def __init__(self):
        self.g = Graph(
            host=os.environ.get("KRR_NEO4J_HOST", "127.0.0.1"),
            port=int(os.environ.get("KRR_NEO4J_PORT", "7687")),
            user=os.environ.get("KRR_NEO4J_USER", "neo4j"),
            password=os.environ["KRR_NEO4J_PASSWORD"],
        )


    def import_data(self):
        sqls= ['match (n) detach delete n']
        with open('graph_data/rels_acompany.json', 'r', encoding='utf-8') as f:
            data_json = json.load(f)
            for lin in data_json:
                sqls.append("merge (n:%s{name:'%s'})" % ('diseases', lin[0]))
                sqls.append("merge (n:%s{name:'%s'})" % ('diseases', lin[2]))
                sqls.append(
                    "match (p:%s),(q:%s) where p.name='%s' and q.name='%s' merge (p)-[rel:%s]->(q)" % (
                       'diseases', 'diseases', lin[0], lin[2], lin[1]))


        with open('graph_data/rels_category.json', 'r', encoding='utf-8') as f:
            data_json = json.load(f)
            for lin in data_json:
                sqls.append("merge (n:%s{name:'%s'})" % ('diseases', lin[0]))
                sqls.append("merge (n:%s{name:'%s'})" % ('departments', lin[2]))
                sqls.append(
                    "match (p:%s),(q:%s) where p.name='%s' and q.name='%s' merge (p)-[rel:%s]->(q)" % (
                       'diseases', 'departments', lin[0], lin[2], lin[1]))


        with open('graph_data/rels_check.json', 'r', encoding='utf-8') as f:
            data_json = json.load(f)
            for lin in data_json:
                sqls.append("merge (n:%s{name:'%s'})" % ('diseases', lin[0]))
                sqls.append("merge (n:%s{name:'%s'})" % ('checks', lin[2]))
                sqls.append(
                    "match (p:%s),(q:%s) where p.name='%s' and q.name='%s' merge (p)-[rel:%s]->(q)" % (
                       'diseases', 'checks', lin[0], lin[2], lin[1]))

        with open('graph_data/rels_commonddrug.json', 'r', encoding='utf-8') as f:
            data_json = json.load(f)
            for lin in data_json:
                sqls.append("merge (n:%s{name:'%s'})" % ('diseases', lin[0]))
                sqls.append("merge (n:%s{name:'%s'})" % ('drugs', lin[2]))
                sqls.append(
                    "match (p:%s),(q:%s) where p.name='%s' and q.name='%s' merge (p)-[rel:%s]->(q)" % (
                        'diseases', 'drugs', lin[0], lin[2], lin[1]))

        with open('graph_data/rels_symptom.json', 'r', encoding='utf-8') as f:
            data_json = json.load(f)
            for lin in data_json:
                sqls.append("merge (n:%s{name:'%s'})" % ('diseases', lin[0]))
                sqls.append("merge (n:%s{name:'%s'})" % ('symptom', lin[2]))
                sqls.append(
                    "match (p:%s),(q:%s) where p.name='%s' and q.name='%s' merge (p)-[rel:%s]->(q)" % (
                        'diseases', 'symptom', lin[0], lin[2], lin[1]))

        for sql in tqdm(sqls):
            # 批量导入
            try:
                self.g.run(sql)
            except Exception as e:
                print(e)
                continue



if __name__ == '__main__':
    #  入口文件
    handel = import_db()
    handel.import_data()
