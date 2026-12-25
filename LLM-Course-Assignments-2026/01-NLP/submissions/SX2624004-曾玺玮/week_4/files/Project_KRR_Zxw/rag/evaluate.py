"""Run the frozen test suite with the original Flask route and the two RAG modes."""

import argparse
from dataclasses import asdict
from datetime import datetime
from importlib import metadata
import json
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from .api import create_app
from .corpus import EVAL_DIR, KRR_DIR, PROJECT_DIR, WORK_DIR, read_jsonl, sha256, write_json
from .generation import SYSTEM_PROMPT
from .graph_retrieval import GRAPH_DIR, RELATIONS
from .retrieval import RetrievalPolicy, VectorRetriever, select_evidence
from .sessions import Document, make_document
from .validate_stage2 import materialize_documents
from .validate_stage3 import require, running_api


MODES = ('legacy', 'vector', 'hybrid')
FROZEN_NAMES = ('dev.jsonl', 'test.jsonl', 'context_documents.jsonl')


def frozen_hashes():
    recorded = json.loads((EVAL_DIR / 'stage2_validation.json').read_text(encoding='utf-8'))['evaluation_sha256']
    actual = {name: sha256(EVAL_DIR / name) for name in FROZEN_NAMES}
    require(actual == recorded, 'The frozen evaluation inputs have changed.')
    return actual


def run_legacy(executable, hashes):
    with TemporaryDirectory(prefix='stage6-legacy-', dir=KRR_DIR / '.runtime') as temporary:
        output = Path(temporary) / 'legacy.json'
        command = [str(executable.resolve()), str(PROJECT_DIR / 'baseline' / 'run_legacy.py'),
                   '--test-set', str(EVAL_DIR / 'test.jsonl'), '--output', str(output)]
        subprocess.run(command, cwd=PROJECT_DIR, check=True)
        run = json.loads(output.read_text(encoding='utf-8'))
    require(run['test_sha256'] == hashes['test.jsonl'], 'Legacy test hash differs.')
    cases = {}
    for row in run.pop('cases'):
        require(row['route_ok'], f"Legacy transport failed for {row['case']}.")
        cases[row['case']] = row
    return {'configuration': run, 'cases': cases}


def seed_session(case, session, work_dir, documents, specs):
    for turn in case.get('history', []):
        if turn['role'] == 'user':
            session.history.append({'question': turn['content']})
            session.topic = turn['content']
    passages, stable_ids, supplied = {}, {}, []
    for doc_id in case.get('context_document_ids', []):
        doc = documents[doc_id]
        text = (work_dir / doc['file']).read_text(encoding='utf-8')
        supplied.append(doc_id)
        for chunk_id, passage in make_document(session.id, specs[doc_id]['title'], text).passages.items():
            passages[chunk_id] = passage
            if doc['evidence_text'] in passage.text:
                stable_ids[chunk_id] = doc['evidence_id']
            else:
                offset = passage.metadata['char_start']
                stable_ids[chunk_id] = f'{doc_id}:offset-{offset}'
        require(doc['evidence_id'] in stable_ids.values(), f'Evidence crosses a session passage boundary: {doc_id}.')
    if supplied:
        session.documents.append(Document(' / '.join(specs[key]['title'] for key in supplied),
                                          sum(len(passage.text) for passage in passages.values()), passages))
    return stable_ids


def run_rag_case(application, client, rag, mode, case, work_dir, documents, specs):
    session = application.state.sessions.create()
    queries = []
    search = rag.retriever.search

    def observe_search(query, count):
        matches = search(query, count)
        queries.append({'query': query, 'candidates': [
            {'chunk_id': match.chunk_id, 'distance': match.distance, 'title': match.metadata['title']}
            for match in matches
        ]})
        return matches

    try:
        stable_ids = seed_session(case, session, work_dir, documents, specs)
        start = perf_counter()
        with patch.object(rag.retriever, 'search', observe_search):
            response = client.post('/api/chat', json={'question': case['question'], 'mode': mode, 'session_id': session.id})
        elapsed = round(perf_counter() - start, 3)
        require(response.status_code == 200, f"{mode}/{case['case_id']} returned HTTP {response.status_code}.")
        result = response.json()
        trace = result['retrieval'] or {}
        require(trace.get('fallback_reason') not in {'graph_unavailable', 'ner_unavailable'},
                f"{mode}/{case['case_id']} encountered a dependency outage.")
        for citation in result['citations']:
            fetched = client.get(citation['source_path'])
            require(fetched.status_code == 200, f"Citation could not be resolved: {case['case_id']}.")
            source = fetched.json()
            require(source['chunk_id'] == citation['chunk_id']
                    and all(excerpt in source['text'] for excerpt in citation['excerpts']), 'Citation text differs.')
            citation['evaluation_id'] = stable_ids.get(source['chunk_id'], source['chunk_id'])
            citation['source_verified'] = True
        selected_sources = []
        for chunk_id in trace.get('evidence_ids', []):
            source = rag.get_source(chunk_id)
            require(source is not None, f'Cannot audit selected evidence {chunk_id}.')
            selected_sources.append({'id': chunk_id, 'title': source.title, 'text': source.text})
        result.update({'http': response.status_code, 'seconds': elapsed, 'searches': queries,
                       'selected_sources': selected_sources,
                       'document_evidence': list(case.get('context_document_ids', []))})
        print(f"{mode} {case['case_id']}: {result['status']} ({elapsed:.3f}s)", flush=True)
        return result
    finally:
        application.state.sessions.remove(session.id)


def development_curve(retriever):
    cases = [case for case in read_jsonl(EVAL_DIR / 'dev.jsonl')
             if any(key.startswith('huatuo-') for key in case['evidence_ids'])
             or case['scenario'] == 'insufficient_evidence']
    policy = RetrievalPolicy()
    missing = sum(case['scenario'] == 'insufficient_evidence' for case in cases)
    matches = {case['case_id']: retriever.search(case.get('standalone_question', case['question']), policy.candidates)
               for case in cases}
    rows = []
    for cutoff in (*[x / 100 for x in range(18, 49, 2)], 0.50, 0.55, 0.60, 0.70):
        gate = RetrievalPolicy(max_distance=cutoff)
        kept = {key: select_evidence(hits, gate) for key, hits in matches.items()}
        no_evidence = [case for case in cases if not kept[case['case_id']]]
        tp = sum(case['scenario'] == 'insufficient_evidence' for case in no_evidence)
        rows.append({'max_distance': cutoff, 'refusals': len(no_evidence), 'refusal_tp': tp,
                     'gold_hits': sum(bool(set(case['evidence_ids']) & {item.chunk_id for item in kept[case['case_id']]})
                                      for case in cases),
                     'refusal_precision': tp / len(no_evidence) if no_evidence else None, 'refusal_recall': tp / missing})
    return {'answerable_n': sum(bool(case['evidence_ids']) for case in cases), 'missing_n': missing,
            'relative_gap': policy.max_distance_gap, 'production_max_distance': policy.max_distance,
            'annotated_standalone_questions': True,
            'top_distances': {key: hits[0].distance if hits else None for key, hits in matches.items()}, 'rows': rows}


def rag_configuration(rag):
    client = rag.generator.client
    tags = client.get('/api/tags')
    tags.raise_for_status()
    model = next((item for item in tags.json()['models'] if item['name'] == rag.generator.model), None)
    require(model is not None, 'The configured Ollama model is missing.')
    return {'python': platform.python_version(),
            'packages': {name: metadata.version(name) for name in ('fastapi', 'chromadb', 'neo4j', 'torch', 'transformers')},
            'ollama_version': client.get('/api/version').json()['version'],
            'model': rag.generator.model, 'model_digest': model['digest'], 'generation_temperature': 0,
            'shared_system_prompt': SYSTEM_PROMPT, 'generation_sha256': sha256(PROJECT_DIR / 'rag' / 'generation.py'),
            'policy': asdict(rag.policy), 'index_manifest': rag.retriever.manifest,
            'locks_sha256': {path.name: sha256(path) for path in KRR_DIR.glob('requirements-*.lock.txt')},
            'graph_files_sha256': {file: sha256(GRAPH_DIR / file) for file, _, _, _ in RELATIONS.values()},
            'ner_files_sha256': {file: sha256(rag.hybrid.graph.recognizer.directory / file)
                                 for file in ('model.safetensors', 'vocab.txt', 'label2id.pkl', 'config.json')}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=(*MODES, 'rag', 'all'), default='all')
    parser.add_argument('--work-dir', type=Path, default=WORK_DIR)
    parser.add_argument('--index-dir', type=Path)
    parser.add_argument('--legacy-python', type=Path, default=KRR_DIR / '.venv-legacy' / 'Scripts' / 'python.exe')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    hashes = frozen_hashes()
    cases = list(read_jsonl(EVAL_DIR / 'test.jsonl'))
    modes = {'all': MODES, 'rag': ('vector', 'hybrid')}.get(args.mode, (args.mode,))
    path = args.output or EVAL_DIR / ('stage6_runs.json' if args.mode == 'all' else f'stage6_{args.mode}.json')
    if path.exists():
        parser.error(f'Output exists, select a new path: {path}')
    results = {'recorded_at': datetime.now().astimezone().isoformat(timespec='seconds'),
               'evaluation_sha256': hashes, 'runs': {}}
    if 'legacy' in modes:
        results['runs']['legacy'] = run_legacy(args.legacy_python, hashes)
    rag_modes = [mode for mode in modes if mode != 'legacy']
    if rag_modes:
        retriever = VectorRetriever(index_dir=args.index_dir, manifest_path=args.work_dir / 'index_manifest.json')
        application = create_app(retriever=retriever)
        with running_api(application) as client:
            rag = application.state.rag_service
            results['rag_configuration'] = rag_configuration(rag)
            documents = materialize_documents(args.work_dir, rag.generator.document_tokenizer)
            specs = {spec['document_id']: spec for spec in read_jsonl(EVAL_DIR / 'context_documents.jsonl')}
            results['documents'] = documents
            results['development_gate'] = development_curve(retriever)
            for mode in rag_modes:
                results['runs'][mode] = {'cases': {
                    case['case_id']: run_rag_case(application, client, rag, mode, case, args.work_dir, documents, specs)
                    for case in cases
                }}
    require(hashes == frozen_hashes(), 'Evaluation inputs changed during the run.')
    write_json(path, results)
    print(f'Evaluation observations saved to {path}', flush=True)


if __name__ == '__main__':
    main()
