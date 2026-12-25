"""Load the experiment graph when requested and record the legacy Flask baseline."""

import argparse
from contextlib import redirect_stdout
from datetime import datetime
from hashlib import file_digest
from importlib import import_module, metadata
from io import StringIO
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter
from unittest.mock import patch

from dotenv import load_dotenv
from py2neo import Graph


PROJECT = Path(__file__).resolve().parents[1]
GRAPH_DATA = PROJECT / 'data_import' / 'graph_data'
GRAPH_FILES = (
    ('rels_acompany.json', 'diseases', 'acompany_with'),
    ('rels_category.json', 'departments', 'cure_department'),
    ('rels_check.json', 'checks', 'need_check'),
    ('rels_commonddrug.json', 'drugs', 'has_common_drug'),
    ('rels_symptom.json', 'symptom', 'has_symptom'),
)
CASES = (
    ('disease', '甲沟炎在图谱中关联哪些就诊科室？仅列资料中的名称。', '甲沟炎', 'cure_department'),
    ('drug', '鱼石脂软膏在图谱中关联哪些疾病？仅列图谱条目。', '鱼石脂软膏', 'has_common_drug'),
    ('symptom', '咽痛在图谱中关联哪些疾病？仅列图谱条目。', '咽痛', 'has_symptom'),
    ('no_match', '图谱代号 KRRSTAGE1ZQ4829 有什么记录？查无资料时请回答未找到。', None, None),
    ('drug_check', '养血生发胶囊在图谱中关联哪些疾病？仅列图谱条目。', '养血生发胶囊', 'has_common_drug'),
)


def sha256(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def graph_records(graph):
    nodes = [
        (tuple(row['labels']), row['name'])
        for row in graph.run('MATCH (n) RETURN labels(n) AS labels, n.name AS name')
    ]
    edges = [
        (tuple(row['source_labels']), row['source'], row['relation'], tuple(row['target_labels']), row['target'])
        for row in graph.run('''
            MATCH (s)-[r]->(t)
            RETURN labels(s) AS source_labels, s.name AS source, type(r) AS relation,
                   labels(t) AS target_labels, t.name AS target
        ''')
    ]
    return nodes, edges


def prepare_graph(graph, load_graph):
    expected_nodes, expected_edges, batches = set(), set(), []
    for filename, label, relation in GRAPH_FILES:
        path = GRAPH_DATA / filename
        records = json.loads(path.read_text(encoding='utf-8'))
        pairs = set()
        for source, kind, target in records:
            if kind != relation or not isinstance(source, str) or not isinstance(target, str):
                raise ValueError(f'Unexpected relation row in {filename}')
            pairs.add((source, target))
            expected_nodes.update(((('diseases',), source), ((label,), target)))
            expected_edges.add((('diseases',), source, relation, (label,), target))
        batches.append((label, relation, sorted(pairs)))

    nodes, edges = graph_records(graph)
    before = {'nodes': len(nodes), 'relationships': len(edges)}
    if load_graph and not nodes and not edges:
        tx = graph.begin()
        try:
            for label, relation, pairs in batches:
                tx.run(f'''
                    UNWIND $pairs AS pair
                    MERGE (source:diseases {{name: pair[0]}})
                    MERGE (target:{label} {{name: pair[1]}})
                    MERGE (source)-[:{relation}]->(target)
                ''', pairs=pairs).data()
            graph.commit(tx)
        except Exception:
            graph.rollback(tx)
            raise
        nodes, edges = graph_records(graph)

    if (len(nodes) != len(expected_nodes) or set(nodes) != expected_nodes
            or len(edges) != len(expected_edges) or set(edges) != expected_edges):
        raise RuntimeError('Experiment graph differs from the source. Use --load-graph on the empty KRR instance.')

    known = graph.run('''
        MATCH (d:diseases {name: $disease})-[:cure_department]->(c:departments)
        RETURN c.name AS department ORDER BY department
    ''', disease='甲沟炎').data()
    if not known:
        raise RuntimeError('The department relationship for the check case is missing.')
    return {
        'before': before,
        'after': {'nodes': len(nodes), 'relationships': len(edges)},
        'known_relationship': {'disease': '甲沟炎', 'departments': [row['department'] for row in known]},
    }


def run_case(legacy, client, kind, question, entity, relation, history=()):
    result = {'case': kind, 'question': question, 'ner_entities': [],
              'selected_entity': None, 'retrieved_context': '', 'generation': None}
    predict = legacy.get_entities_result
    retrieve = legacy.neo4j_handle.chat_neo4j
    post = legacy.requests.post

    def record_entities(text):
        result['ner_entities'] = predict(text)
        return result['ner_entities']

    def record_context(selected):
        result['selected_entity'] = selected
        result['retrieved_context'] = retrieve(selected)
        return result['retrieved_context']

    def record_model(url, **kwargs):
        response = post(url, **kwargs)
        generation = {'http_status': response.status_code, 'requested_model': kwargs['json']['model']}
        result['generation'] = generation
        if response.ok:
            try:
                body = response.json()
                generation['reported_model'] = body.get('model')
                usage = body.get('usage') or {}
                generation['usage'] = {key: usage[key] for key in ('prompt_tokens', 'completion_tokens', 'total_tokens') if key in usage}
            except (ValueError, AttributeError, TypeError):
                pass
        return response

    start = perf_counter()
    with (patch.object(legacy, 'get_entities_result', side_effect=record_entities),
          patch.object(legacy.neo4j_handle, 'chat_neo4j', side_effect=record_context),
          patch.object(legacy.requests, 'post', side_effect=record_model),
          redirect_stdout(StringIO())):
        content = [{'type': turn['role'], 'text': turn['content']} for turn in history]
        response = client.post('/api/tryChat', json={'content': [*content, {'type': 'user', 'text': question}]})
    result.update(seconds=round(perf_counter() - start, 3), flask_status=response.status_code)
    result['answer'] = response.get_json(silent=True)
    result['route_ok'] = (
        response.status_code == 200
        and (result['generation'] or {}).get('http_status') == 200
        and isinstance(result['answer'], str) and bool(result['answer'].strip())
        and result['answer'] != '模型服务暂不可用。'
    )
    result['verified'] = (
        result['route_ok'] and result['selected_entity'] == entity
        and (f'{entity}的{relation}为' in result['retrieved_context'] if entity else not result['retrieved_context'])
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--load-graph', action='store_true', help='Load the source graph into the empty KRR instance.')
    parser.add_argument('--output', type=Path, required=True, help='Path to a new results JSON file.')
    parser.add_argument('--case', action='append', choices=[case[0] for case in CASES],
                        help='Record a selected case. Defaults to all cases.')
    parser.add_argument('--test-set', type=Path, help='Run the original Flask route on a fixed JSONL suite.')
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f'Output already exists: {output}')
    if args.test_set and args.case:
        parser.error('--test-set and --case are mutually exclusive.')
    suite = None
    if args.test_set:
        path = args.test_set.resolve()
        suite = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
        test_hash = sha256(path)

    krr = PROJECT.parent
    load_dotenv(krr / '.env')
    host = os.environ.get('KRR_NEO4J_HOST', '127.0.0.1')
    port = int(os.environ.get('KRR_NEO4J_PORT', '7687'))
    if args.load_graph and (host, port) != ('127.0.0.1', 7687):
        parser.error('--load-graph requires the dedicated KRR listener at 127.0.0.1:7687.')
    if os.environ.get('KRR_LEGACY_PROVIDER', 'deepseek').strip().lower() != 'deepseek':
        parser.error('The recorded baseline uses KRR_LEGACY_PROVIDER=deepseek.')

    graph = Graph(host=host, port=port, name='neo4j', user=os.environ.get('KRR_NEO4J_USER', 'neo4j'),
                  password=os.environ['KRR_NEO4J_PASSWORD'])
    graph_summary = prepare_graph(graph, args.load_graph)
    graph_summary['neo4j_version'] = graph.evaluate('CALL dbms.components() YIELD versions RETURN versions[0]')
    os.environ.setdefault('HF_HOME', str(krr / '.runtime' / 'hf-cache'))
    if not Path(os.environ['HF_HOME']).is_absolute():
        os.environ['HF_HOME'] = str(krr / os.environ['HF_HOME'])
    os.chdir(PROJECT / 'system')
    sys.path.insert(0, str(Path.cwd()))
    legacy = import_module('app')

    model_files = PROJECT / 'system' / 'ner' / 'output' / 'model'
    inputs = [PROJECT / 'system' / name for name in ('app.py', 'predict_ner.py', 'ner/source/models.py')]
    inputs.extend(model_files / name for name in ('ner_model.ckpt', 'label2id.pkl', 'vocab.txt', 'tokenizer_config.json'))
    inputs.extend(GRAPH_DATA / name for name, _, _ in GRAPH_FILES)
    results = {
        'recorded_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'python': platform.python_version(),
        'versions': {name: metadata.version(name) for name in ('flask', 'py2neo', 'torch', 'transformers', 'pytorch-crf')},
        'provider': 'DeepSeek official API',
        'prompt_template': legacy.neo4j_handle.prompt,
        'input_sha256': {path.relative_to(PROJECT).as_posix(): sha256(path) for path in inputs},
        'graph': graph_summary,
        'cases': [],
    }
    with legacy.app.test_client() as client:
        if suite is not None:
            results['test_sha256'] = test_hash
            for item in suite:
                key = item['case_id']
                result = run_case(legacy, client, key, item['question'], None, None, item.get('history', []))
                result.pop('verified')
                results['cases'].append(result)
                print(f"legacy {key}: {'HTTP 200' if result['route_ok'] else 'transport failed'} ({result['seconds']:.3f}s)",
                      flush=True)
        else:
            for case in CASES:
                if args.case and case[0] not in args.case:
                    continue
                result = run_case(legacy, client, *case)
                results['cases'].append(result)
                print(f"{case[0]}: {'passed' if result['verified'] else 'failed'} ({result['seconds']:.3f}s)", flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(results, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(f'Baseline saved to {output}')
    return 0 if all(case['route_ok'] for case in results['cases']) else 1


if __name__ == '__main__':
    sys.exit(main())
