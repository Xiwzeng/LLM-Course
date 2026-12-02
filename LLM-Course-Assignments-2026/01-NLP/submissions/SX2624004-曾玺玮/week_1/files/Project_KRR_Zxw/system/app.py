import os
from http import HTTPStatus
from pathlib import Path
import requests
from dotenv import load_dotenv
from flask import Flask, jsonify, request
from flask_cors import CORS
from py2neo import Graph
from predict_ner import get_entities_result

KRR_ROOT = Path(__file__).resolve().parents[2]
DEEPSEEK_CHAT_URL = 'https://api.deepseek.com/chat/completions'
load_dotenv(KRR_ROOT / '.env')
app = Flask(__name__)
CORS(app,supports_credentials=True)




class neo4j_db():
    '''neo4j的操作'''

    def __init__(self):
        self.graph = Graph(
            host=os.environ.get("KRR_NEO4J_HOST", "127.0.0.1"),
            port=int(os.environ.get("KRR_NEO4J_PORT", "7687")),
            user=os.environ.get("KRR_NEO4J_USER", "neo4j"),
            password=os.environ["KRR_NEO4J_PASSWORD"],
        )

        sql = 'MATCH (n) RETURN DISTINCT labels(n) AS labels'
        result = self.graph.run(sql)
        self.label_lists = []
        for lin in result:
            self.label_lists.append(lin[0][0])

        self.prompt = "【指令】根据已知信息，简洁和专业的来回答问题。如果无法从中得到答案，可以适当的发挥想象，答案请使用中文。\n\
                      \n【已知信息】{{context}}\n\n【问题】{{question}}\n"

        sql = 'MATCH (n) RETURN n.name as name,labels(n) AS labels'
        result = self.graph.run(sql)
        self.entity_dict = {}
        for lin in result:
            self.entity_dict[lin['name']] = lin['labels'][0]
        self.entity_list = [lin for lin in self.entity_dict]


        self.list = ['checks','departments','diseases','drugs','symptom']


        self.label_list = []
        for lin in self.list:
            self.label_list.append({'name': lin})


    def chat(self, question):
        entity = ''
        #  实体识别
        max_len = 0
        for lin in self.entity_list:
            if lin in question and len(lin) > max_len:
                entity = lin
                max_len = len(lin)
        if entity:
            context = self.chat_neo4j(entity)
            answer = self.generate_answer(question, context)
        else:
            answer = self.generate_answer(question, '')
        return answer

    def chat_neo4j(self, entity):
        '''问答流程'''

        context = ''
        #  知识问答
        sql = "match p=(n)-[r]-(m) where n.name='%s' return m.name as name,type(r) as rname"%(entity)
        result = self.graph.run(sql).data()

        if result:
            for lin in result:
                if not context:
                    context = entity+'的'+lin['rname']+'为'+lin['name']+'\n'
                else:
                    context = context+'，'+entity+'的'+lin['rname']+'为'+lin['name']+'\n'

        # 取n节点的属性
        sql = 'MATCH (n) where n.name="%s" return properties(n) as n_props'%(entity)
        result = self.graph.run(sql).data()
        print(result)
        if result:
            for lin in result:
                if not context:
                    context = entity+'的属性为'+str(lin['n_props'])+'\n'
                else:
                    context = context+'，'+entity+'的属性为'+str(lin['n_props'])+'\n'
        print(context)
        return context

    def jaccard_sim(self, sent1, sent2):
        return len(set(sent1).intersection(set(sent2))) / len(set(sent1).union(set(sent2)))

    def chat_(self, question):
        result_entity = get_entities_result(question)
        answer ,entity= '',''
        print(result_entity)
        if result_entity:
            entity = result_entity[0]['value']
            is_sql = 'match (n) where n.name="%s" return n.name' % (entity)
            result = self.graph.run(is_sql).data()
            if not result:  # 这里是库中没有实体的情况
                for linn in self.entity_list:
                    score = self.jaccard_sim(linn, entity)
                    if score > 0.8:
                        entity = linn
                        break
        if not entity:
            max_len = 0
            for lin in self.entity_list:
                if lin in question and len(lin) > max_len:
                    entity = lin
                    max_len = len(lin)
        if entity:
            context = self.chat_neo4j(entity)
            answer = self.generate_answer(question, context)
        else:
            answer = self.generate_answer(question, '')
        return answer




    def generate_answer(self, question, context):
        provider = os.environ.get('KRR_LEGACY_PROVIDER', 'deepseek').strip().lower()
        prompt = self.prompt.replace('{context}', context).replace('{question}', question)
        payload = {'messages': [{'role': 'user', 'content': prompt}], 'stream': False}
        headers = {}

        if provider == 'deepseek':
            key_path = KRR_ROOT / os.environ.get('KRR_DEEPSEEK_KEY_FILE', 'api.txt')
            try:
                api_key = key_path.read_text(encoding='utf-8-sig').strip()
            except (OSError, UnicodeError):
                api_key = ''
            if not api_key or any(character.isspace() for character in api_key):
                return 'DeepSeek API 密钥未配置，请检查 KRR 中的 api.txt。'
            url = DEEPSEEK_CHAT_URL
            headers = {'Authorization': f'Bearer {api_key}'}
            payload.update(
                model=os.environ.get('KRR_DEEPSEEK_MODEL', 'deepseek-flash'),
                thinking={'type': 'disabled'},
                max_tokens=2048,
            )
        elif provider == 'ollama':
            url = os.environ.get('KRR_OLLAMA_URL', 'http://127.0.0.1:11434').rstrip('/') + '/api/chat'
            payload['model'] = os.environ.get('KRR_OLLAMA_MODEL', 'qwen3:4b-instruct-2507-q4_K_M')
        else:
            return '问答模型配置无效，请检查 KRR_LEGACY_PROVIDER。'

        try:
            response = requests.post(
                url,
                headers=headers,
                json=payload,
                timeout=float(os.environ.get('KRR_LLM_TIMEOUT', '300')),
                allow_redirects=False,
            )
            if response.status_code != HTTPStatus.OK:
                app.logger.warning('Model request failed (%s, HTTP %s).', provider, response.status_code)
                return '模型服务暂不可用。'
            result = response.json()
            message = result['choices'][0]['message'] if provider == 'deepseek' else result['message']
            return message['content'].rsplit('</think>', 1)[-1].strip()
        except (requests.RequestException, ValueError, KeyError, IndexError, TypeError, AttributeError):
            app.logger.warning('Model response could not be used (%s).', provider)
            return '模型服务暂不可用。'

neo4j_handle = neo4j_db()

@app.route('/api/tryChat', methods=['GET', 'POST'])
def tryChat():

    json_data = request.json
    content_list = json_data['content']
    user_history,bot_history = [],[]
    for lin in content_list:
        text = lin['text']
        if lin['type']=='user':
            user_history.append(text)
        else:
            bot_history.append(text)
    answer = neo4j_handle.chat_(user_history[-1])
    return jsonify(answer)





if __name__ == '__main__':
    app.run(debug=True)
