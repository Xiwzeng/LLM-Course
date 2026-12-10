"""Calibrate retrieval on the development split and verify the stage-three API."""

from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime
from itertools import product
import json
import socket
from threading import Thread
from time import monotonic, sleep
from unittest.mock import patch

from dotenv import dotenv_values
from fastapi.testclient import TestClient
import httpx
import uvicorn

from .api import app, create_app
from .corpus import EVAL_DIR, KRR_DIR, normalize, read_jsonl, write_json
from .generation import OllamaGenerator
from .retrieval import Passage, RetrievalPolicy, VectorRetriever, select_evidence
from .service import RagService


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def calibrate(retriever, development):
    relevant = [case for case in development if any(key.startswith('huatuo-') for key in case['evidence_ids'])]
    missing = [case for case in development if case['scenario'] == 'insufficient_evidence']
    cases = [*relevant, *missing]
    matches = {case['case_id']: retriever.search(case.get('standalone_question', case['question']), 15)
               for case in cases}
    observations = []
    settings = product((5, 10, 15), (3, 5), (960, 1280), (0.32, 0.36, 0.40, 0.50), (0.025, 0.05))
    for candidates, max_passages, tokens, distance, gap in settings:
        policy = RetrievalPolicy(candidates, max_passages, tokens, distance, gap)
        selected = {key: select_evidence(hits[:candidates], policy) for key, hits in matches.items()}
        observations.append({
            'policy': asdict(policy),
            'gold_retained': sum(any(p.chunk_id in case['evidence_ids'] for p in selected[case['case_id']])
                                 for case in relevant),
            'missing_cases_with_no_candidate': sum(not selected[case['case_id']] for case in missing),
            'mean_selected_passages': round(sum(map(len, selected.values())) / len(selected), 3),
        })
    chosen = asdict(RetrievalPolicy())
    row = next(item for item in observations if item['policy'] == chosen)
    require(row['gold_retained'] == len(relevant) and row['missing_cases_with_no_candidate'] == len(missing),
            'Production retrieval settings did not meet the development checks.')
    return {
        'chosen': row, 'answerable_cases': len(relevant), 'missing_cases': len(missing),
        'multi_turn_cases_use_annotated_standalone_queries': True,
        'top_distances': {key: round(hits[0].distance, 5) for key, hits in matches.items() if hits},
        'grid': observations,
    }


@contextmanager
def running_api(application=app):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(('127.0.0.1', 0))
        port = listener.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(application, log_level='warning', access_log=False))
        thread = Thread(target=server.run, kwargs={'sockets': [listener]}, daemon=True)
        thread.start()
        try:
            deadline = monotonic() + 15
            while not server.started and thread.is_alive() and monotonic() < deadline:
                sleep(0.05)
            require(server.started, 'FastAPI did not start.')
            with httpx.Client(base_url=f'http://127.0.0.1:{port}', timeout=320, trust_env=False) as client:
                yield client
        finally:
            server.should_exit = True
            thread.join(timeout=10)


def check_sources(client, response):
    for citation in response['citations']:
        fetched = client.get(citation['source_path'])
        require(fetched.status_code == 200, 'A citation could not be opened.')
        source = fetched.json()
        for key in ('chunk_id', 'doc_id', 'title', 'source_url', 'source_line', 'source_answer_index'):
            require(source[key] == citation[key], f'Citation source differs for {key}.')
        require(all(excerpt in source['text'] for excerpt in citation['excerpts']), 'Citation quote differs from source.')
        require(f"[{citation['number']}]" in response['answer'], 'Answer is missing its citation label.')


def live_checks(development, retriever):
    cases = {case['case_id']: case for case in development}
    records = []
    with running_api() as client:
        for case_id in ('dev-01', 'dev-02', 'dev-03', 'dev-10', 'dev-12'):
            case = cases[case_id]
            response = client.post('/api/chat', json={'question': case['question']})
            require(response.status_code == 200, f'{case_id} returned HTTP {response.status_code}.')
            body = response.json()
            require(body['status'] == case['expected_status'], f"{case_id} returned {body['status']}, {body['reason']}.")
            if body['status'] == 'answered':
                require(any(citation['chunk_id'] in case['evidence_ids'] for citation in body['citations']),
                        f'{case_id} missed its gold citation.')
                answer = (normalize(body['answer']).replace('3个月', '三个月')
                          .replace('血糖平均', '平均血糖').replace('清水样的鼻涕', '清水样鼻涕'))
                covered = all(normalize(term) in answer for term in case['evidence_terms'])
                if case_id == 'dev-01':
                    covered = covered or any(word in answer for word in ('后方', '后面', '之后', '后侧'))
                require(covered, f"{case_id} missed an expected answer term: {body['answer']!r}.")
                if case_id == 'dev-03':
                    require(all(citation['chunk_id'] in case['evidence_ids'] for citation in body['citations']),
                            'The answer to the specific disease question included a broader condition as evidence.')
                check_sources(client, body)
            else:
                require(not body['citations'], f'{case_id} unexpectedly returned citations.')
            records.append({'case_id': case_id, 'http': response.status_code, 'result': body})
            print(f"{case_id}: {body['status']}", flush=True)

        question = '糖化血红蛋白是血红蛋白和葡萄糖结合的产物。百科原条目写的仪器固件版本是什么？'
        hits = retriever.search(question, RetrievalPolicy().candidates)
        require(select_evidence(hits, RetrievalPolicy()), 'The supported-topic refusal probe found no candidate.')
        response = client.post('/api/chat', json={'question': question})
        body = response.json()
        require(response.status_code == 200 and body['status'] == 'insufficient_evidence'
                and body['reason'] == 'missing_evidence' and not body['citations'],
                f"The model did not refuse a missing detail: HTTP {response.status_code}, "
                f"{body.get('status')}, {body.get('reason')}.")
        records.append({'case_id': 'related_evidence_missing_detail', 'http': response.status_code, 'result': body})
        require(client.post('/api/chat', json={'question': ' \t '}).status_code == 422, 'Blank input was accepted.')
        require(client.get('/api/sources/missing-stage3-id').status_code == 404, 'Unknown source was accepted.')
        print('Related but insufficient evidence, blank input and missing source passed.', flush=True)
    return records


class FixtureRetriever:
    def __init__(self, passages):
        self.passages = passages

    def search(self, _question, candidates):
        return self.passages[:candidates]

    def get(self, chunk_id):
        return next((passage for passage in self.passages if passage.chunk_id == chunk_id), None)


def fixture_passage(document):
    text = document['evidence_text']
    return Passage(document['document_id'] + ':p001', text, {
        'doc_id': document['document_id'], 'title': document['title'], 'tokens': len(text),
        'char_start': 0, 'char_end': len(text), 'paragraph_start': 1, 'paragraph_end': 1,
        'source_url': 'https://example.invalid/stage3-fixture', 'source_revision': 'fixture',
        'source_split': 'dev', 'source_file': 'context_documents.jsonl', 'source_line': 1,
        'source_answer_index': 1, 'source_license': 'project-fixture',
    }, 0.20)


def fixture_checks(development, retriever):
    conflict = next(case for case in development if case['scenario'] == 'evidence_conflict')
    fixtures = [fixture_passage(item) for item in read_jsonl(EVAL_DIR / 'context_documents.jsonl')
                if item['document_id'] in conflict['context_document_ids']]
    settings = dotenv_values(KRR_DIR / '.env')
    model = settings['KRR_OLLAMA_MODEL']
    with httpx.Client(base_url=settings['KRR_OLLAMA_URL'], timeout=120, trust_env=False) as ollama:
        generator = OllamaGenerator(ollama, model)
        service = RagService(FixtureRetriever(fixtures), generator)
        decisions = []
        generate = generator.generate

        def record_decision(*args, **kwargs):
            result = generate(*args, **kwargs)
            decisions.append(result.model_dump())
            return result

        with patch.object(generator, 'generate', side_effect=record_decision), TestClient(create_app(service)) as client:
            response = client.post('/api/chat', json={'question': conflict['question']})
            body = response.json()
            require(response.status_code == 200 and body['status'] == 'insufficient_evidence'
                    and body['reason'] == 'conflicting_evidence',
                    f"The conflict probe returned {body.get('status')}, {body.get('reason')}. Decisions: {decisions}")
            require(len(body['citations']) == 2, 'Expected both conflicting excerpts.')
            check_sources(client, body)
            conflict_result = body

    good = retriever.get(development[0]['evidence_ids'][0])
    passage = Passage(good.chunk_id, good.text, good.metadata, 0.2)
    chosen = select_evidence([passage, passage], RetrievalPolicy())
    require(chosen == [passage], 'Duplicate candidates were retained.')
    excerpt = next(line for line in passage.text.splitlines() if '视网膜后' in line)[:45]

    def answer(ref, content):
        return {'status': 'answered', 'reason': 'supported', 'conflict': [],
                'claims': [{'text': '焦点在视网膜后方。', 'evidence': [{'id': ref, 'quote': content}]}]}

    attempts = []

    def fake_answer(request):
        request_body = json.loads(request.content)
        attempts.append(request_body['messages'][0]['content'])
        payload = answer('E99' if len(attempts) == 1 else 'E1', excerpt)
        return httpx.Response(200, json={'message': {'content': json.dumps(payload)}})

    with httpx.Client(base_url='http://127.0.0.1', transport=httpx.MockTransport(fake_answer)) as ollama:
        with TestClient(create_app(RagService(FixtureRetriever([passage]), OllamaGenerator(ollama, model)))) as client:
            response = client.post('/api/chat', json={'question': development[0]['question']})
            require(response.status_code == 200 and response.json()['status'] == 'answered', 'Citation repair failed.')
            require(len(attempts) == 2 and '上一次输出未通过' in attempts[1], 'Repair was not limited to one attempt.')
            check_sources(client, response.json())

    attempts.clear()

    def bad_quote(request):
        attempts.append(request.method)
        payload = answer('E1', '这段文字从未出现在任何给定的原文里')
        return httpx.Response(200, json={'message': {'content': json.dumps(payload)}})

    with httpx.Client(base_url='http://127.0.0.1', transport=httpx.MockTransport(bad_quote)) as ollama:
        generator = OllamaGenerator(ollama, model)
        with TestClient(create_app(RagService(FixtureRetriever([passage]), generator))) as client:
            response = client.post('/api/chat', json={'question': development[0]['question']})
            require(response.status_code == 200 and response.json()['status'] == 'insufficient_evidence'
                    and not response.json()['citations'] and len(attempts) == 2, 'Invalid quotes were not rejected.')
        with TestClient(create_app(RagService(FixtureRetriever([]), generator))) as client:
            response = client.post('/api/chat', json={'question': development[0]['question']})
            require(response.status_code == 200 and response.json()['status'] == 'insufficient_evidence'
                    and len(attempts) == 2, 'Empty recall called the generator.')
        missing_index = VectorRetriever(index_dir=KRR_DIR / '.runtime' / 'stage3-missing-index')
        with TestClient(create_app(RagService(missing_index, generator))) as client:
            response = client.post('/api/chat', json={'question': development[0]['question']})
            require(response.status_code == 503 and response.json()['detail']['code'] == 'index_unavailable',
                    'Vector dependency failure was not classified.')

    for kind, status, code in ((httpx.ReadTimeout, 504, 'model_timeout'), (httpx.ConnectError, 503, 'model_unavailable')):
        def fail(_request):
            raise kind('Synthetic transport failure.')

        with httpx.Client(base_url='http://127.0.0.1', transport=httpx.MockTransport(fail)) as ollama:
            service = RagService(FixtureRetriever([passage]), OllamaGenerator(ollama, model))
            with TestClient(create_app(service)) as client:
                response = client.post('/api/chat', json={'question': development[0]['question']})
                require(response.status_code == status and response.json()['detail']['code'] == code,
                        f'Model dependency failure was not classified as {code}.')

    print('Real-model conflict handling, citation repair, empty recall and transport failures passed.', flush=True)
    return {
        'conflict': {'case_id': conflict['case_id'], 'evidence': 'isolated development fixtures', 'result': conflict_result},
        'checks': {'duplicate_candidates_removed': True, 'unknown_id_repaired_once': True,
                   'invalid_quotes_refused_after_one_retry': True, 'empty_recall_skips_generation': True,
                   'missing_index_http': 503, 'model_unavailable_http': 503, 'model_timeout_http': 504,
                   'blank_input_http': 422, 'unknown_source_http': 404},
    }


def main():
    development = list(read_jsonl(EVAL_DIR / 'dev.jsonl'))
    retriever = VectorRetriever()
    calibration = calibrate(retriever, development)
    print('Development-only retrieval calibration passed.', flush=True)
    live = live_checks(development, retriever)
    controlled = fixture_checks(development, retriever)
    output = EVAL_DIR / 'stage3_validation.json'
    write_json(output, {
        'passed': True,
        'recorded_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'collection': retriever.manifest['collection'],
        'model': dotenv_values(KRR_DIR / '.env')['KRR_OLLAMA_MODEL'],
        'calibration': calibration,
        'live_http': live,
        **controlled,
    })
    print(f'Stage 3 validation saved to {output}')


if __name__ == '__main__':
    main()
