"""Compare vector and hybrid retrieval on development cases and verify fallback."""

from dataclasses import asdict
from datetime import datetime
import json
import socket
from time import perf_counter

from dotenv import dotenv_values

from .api import app, create_app
from .corpus import EVAL_DIR, KRR_DIR, read_jsonl, sha256, write_json
from .graph_retrieval import GRAPH_DIR, GraphRetriever
from .hybrid_retrieval import HybridRetriever
from .service import RagService
from .validate_stage3 import fixture_checks, live_checks, require, running_api
from .validate_stage4 import ask_browser, open_browser, open_citation


def compare_development(rag, cases):
    rows = []
    for case in cases:
        corpus_gold = [item for item in case['evidence_ids'] if item.startswith('huatuo-')]
        if not corpus_gold and case['scenario'] != 'insufficient_evidence':
            continue
        question = case.get('standalone_question', case['question'])
        row = {'case_id': case['case_id'], 'question': question, 'gold': corpus_gold, 'modes': {}}
        for mode in ('vector', 'hybrid'):
            _, trace = rag.retrieve(question, mode)
            actual = set(trace.evidence_ids)
            row['modes'][mode] = {'trace': trace.model_dump(), 'gold_hit': bool(actual & set(corpus_gold))}
        rows.append(row)
    answerable = [row for row in rows if row['gold']]
    no_evidence = [row for row in rows if not row['gold']]
    summary = {mode: {
        'gold_hits': sum(row['modes'][mode]['gold_hit'] for row in answerable),
        'empty_recall_on_missing': sum(not row['modes'][mode]['trace']['evidence_ids'] for row in no_evidence),
    } for mode in ('vector', 'hybrid')}
    require(all(metrics == {'gold_hits': len(answerable), 'empty_recall_on_missing': len(no_evidence)}
                for metrics in summary.values()), f'Corpus recall changed on the frozen development cases: {summary}')
    return {'answerable': len(answerable), 'missing': len(no_evidence), 'summary': summary, 'cases': rows}


def ask(client, question, mode):
    start = perf_counter()
    response = client.post('/api/chat', json={'question': question, 'mode': mode})
    require(response.status_code == 200, f'HTTP {response.status_code} for {mode}: {response.text}')
    return {'http': response.status_code, 'seconds': round(perf_counter() - start, 3), **response.json()}


def verify_graph_citations(client, result):
    verified = []
    for citation in result['citations']:
        if citation['source_type'] != 'graph':
            continue
        response = client.get(citation['source_path'])
        require(response.status_code == 200, 'Graph source is not available through its citation ID.')
        source = response.json()
        require(source['source_type'] == 'graph' and source['source_line'] == citation['source_line']
                and all(excerpt in source['text'] for excerpt in citation['excerpts']), 'Graph evidence source differs.')
        path = GRAPH_DIR / source['source_file']
        records = json.loads(path.read_text(encoding='utf-8'))
        triplet = records[source['source_line'] - 1]
        require(source['source_revision'] == sha256(path), 'Graph source checksum differs.')
        require(any((edge['subject'], edge['relation'], edge['object']) == tuple(triplet)
                    for edge in result['retrieval']['edges']), 'Graph citation does not resolve to a returned Neo4j edge.')
        verified.append({'chunk_id': citation['chunk_id'], 'file': source['source_file'],
                         'row': source['source_line'], 'triplet': triplet})
    return verified


def compare_graph_development(client, cases):
    rows = []
    for fixture in cases:
        row = {'case_id': fixture['case_id'], 'scenario': fixture['scenario'], 'question': fixture['question'],
               'gold': fixture['evidence_ids'], 'modes': {}}
        for mode in ('vector', 'hybrid'):
            result = ask(client, fixture['question'], mode)
            result['cited_sources_verified'] = verify_graph_citations(client, result)
            result['all_expected_records_retrieved'] = set(fixture['evidence_ids']) <= set(result['retrieval']['evidence_ids'])
            result['all_expected_records_cited'] = set(fixture['evidence_ids']) <= {item['chunk_id'] for item in result['citations']}
            result['answer_terms_covered'] = all(term in result['answer'] for term in fixture['answer_terms'])
            row['modes'][mode] = result
        hybrid = row['modes']['hybrid']
        names = {item['name'] for item in hybrid['retrieval']['entities']}
        require(set(fixture['required_entities']) <= names and hybrid['retrieval']['used_mode'] == 'hybrid',
                f"Graph entity linking failed on {fixture['case_id']}: {hybrid['retrieval']}")
        require(hybrid['status'] == 'answered' and hybrid['answer_terms_covered'] and hybrid['all_expected_records_cited'],
                f"Graph answer or citations were incomplete on {fixture['case_id']}: {hybrid}")
        rows.append(row)
        print(f"{fixture['case_id']}: vector={row['modes']['vector']['status']}, hybrid={hybrid['status']}", flush=True)
    summary = {mode: {
        'answered': sum(row['modes'][mode]['status'] == 'answered' for row in rows),
        'all_gold_records_retrieved': sum(row['modes'][mode]['all_expected_records_retrieved'] for row in rows),
        'all_gold_records_cited': sum(row['modes'][mode]['all_expected_records_cited'] for row in rows),
        'answered_with_all_gold_citations': sum(row['modes'][mode]['status'] == 'answered'
                                                and row['modes'][mode]['answer_terms_covered']
                                                and row['modes'][mode]['all_expected_records_cited'] for row in rows),
    } for mode in ('vector', 'hybrid')}
    return {'summary': summary, 'cases': rows}


def check_outage(rag, settings, question):
    with socket.socket() as unused:
        unused.bind(('127.0.0.1', 0))
        graph = GraphRetriever({**settings, 'KRR_NEO4J_HOST': '127.0.0.1',
                                'KRR_NEO4J_PORT': unused.getsockname()[1]}, recognizer=rag.hybrid.graph.recognizer)
        service = RagService(rag.retriever, rag.generator, rag.policy, hybrid=HybridRetriever(graph))
        try:
            with running_api(create_app(service)) as client:
                vector = ask(client, question, 'vector')
                require('driver' not in graph.__dict__, 'Vector mode initialized Neo4j.')
                require(vector['status'] == 'answered' and vector['retrieval']['evidence_ids'],
                        f"Expected a supported vector baseline, got {vector['status']}.")
                fallback = ask(client, question, 'hybrid')
                require('driver' in graph.__dict__, 'Hybrid never attempted to query Neo4j.')
                require(fallback['status'] == 'answered' and fallback['retrieval']['fallback_reason'] == 'graph_unavailable'
                        and fallback['retrieval']['used_mode'] == 'vector'
                        and fallback['retrieval']['evidence_ids'] == vector['retrieval']['evidence_ids'],
                        f'Graph connection failure did not preserve vector evidence: {fallback}')
                return {'question': question, 'baseline': vector, 'fallback': fallback, 'vector_initialized_driver': False,
                        'outage_method': 'local bound TCP port with no Neo4j listener'}
        finally:
            graph.close()


def verify_ner(rag):
    recognizer = rag.hybrid.graph.recognizer
    prompt = '甲真菌病可以用养血生发胶囊吗？'
    spans = recognizer.extract(prompt)
    first_load = recognizer.resources
    again = recognizer.extract(prompt)
    require(len(spans) >= 2 and spans == again and recognizer.resources is first_load, 'NER resources or span count differ.')
    require(all(prompt[item.begin:item.end] == item.text for item in spans), 'Incorrect NER offsets.')
    linked_question = '甲沟炎有哪些症状？'
    _, linked = rag.retrieve(linked_question, 'hybrid')
    require(any(entity.name == '甲沟炎' and entity.matched_by == 'ner' for entity in linked.entities)
            and any(edge.subject == '甲沟炎' and edge.relation == 'has_symptom' for edge in linked.edges)
            and linked.used_mode == 'hybrid', f'A complete NER span did not participate in hybrid retrieval: {linked}')
    _, trace_empty = rag.retrieve('KRR-QA-NONE-UNLINKED-ABX', 'hybrid')
    require(trace_empty.fallback_reason == 'no_linked_entity' and trace_empty.used_mode == 'vector',
            'Empty entity linking did not fall back.')
    question = '甲沟炎有哪些症状？' + '请按资料整理。' * 20
    _, long_trace = rag.retrieve(question, 'hybrid')
    require(long_trace.fallback_reason == 'question_too_long_for_ner'
            and long_trace.evidence_ids == long_trace.vector_evidence_ids
            and long_trace.used_mode == 'vector', 'Long questions did not preserve vector recall.')
    return {'reused_resources': True, 'query': prompt, 'spans': [asdict(span) for span in spans],
            'graph_link_from_ner': {'question': linked_question, 'trace': linked.model_dump()},
            'unlinked_entities': trace_empty.model_dump(), 'long_question': long_trace.model_dump()}


def main():
    settings = dotenv_values(KRR_DIR / '.env')
    core = list(read_jsonl(EVAL_DIR / 'dev.jsonl'))
    graph_dev = list(read_jsonl(EVAL_DIR / 'stage5_graph_dev.jsonl'))
    with running_api() as client:
        rag = app.state.rag_service
        supplemental = compare_graph_development(client, graph_dev)
        development = compare_development(rag, core)
        ner = verify_ner(rag)
        fallback = check_outage(rag, settings, next(case['question'] for case in core if case['case_id'] == 'dev-03'))
        with open_browser(client.base_url) as browser:
            browser.evaluate("document.querySelector('#retrieval-mode').value = 'hybrid'")
            result = ask_browser(browser, graph_dev[0]['question'])
            require(result['http'] == 200 and result['body']['retrieval']['used_mode'] == 'hybrid', 'Web mode failed.')
            require('本地图谱' in open_citation(browser), 'The browser did not display graph provenance.')
        model = rag.generator.model
        policy = asdict(rag.policy)
    live_checks(core, rag.retriever)
    fixture_checks(core, rag.retriever)
    write_json(EVAL_DIR / 'stage5_validation.json', {
        'recorded_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'passed': True, 'model': model, 'shared_policy': policy, 'browser_hybrid_passed': True,
        'evaluation_sha256': {name: sha256(EVAL_DIR / name) for name in ('dev.jsonl', 'stage5_graph_dev.jsonl')},
        'core_development_retrieval': development, 'supplemental_graph_development': supplemental,
        'ner': ner, 'fallback': fallback, 'stage3_answer_and_citation_regression_passed': True,
    })
    print('Stage 5 passed. Development comparison, NER, Neo4j fallback and Demo mode verified.', flush=True)


if __name__ == '__main__':
    main()
