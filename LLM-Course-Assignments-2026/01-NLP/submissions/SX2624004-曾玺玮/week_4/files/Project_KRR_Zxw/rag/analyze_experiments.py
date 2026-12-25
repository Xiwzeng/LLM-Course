"""Analyze archived evidence use and compare development-set query formulations."""

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path

from .api import create_app
from .corpus import EVAL_DIR, WORK_DIR, read_jsonl, sha256, write_json
from .evaluate import frozen_hashes, run_rag_case
from .retrieval import select_evidence
from .validate_stage3 import require, running_api


def first_gold_rank(ids, gold):
    return next((rank for rank, key in enumerate(ids, 1) if key in gold), None)


def archives(cases, runs, scores):
    retrieval_summary = {}
    graph_items = []
    for mode in ('vector', 'hybrid'):
        library_cases = []
        judged = {row['case_id']: row for row in scores['modes'][mode]['cases']}
        for case in cases:
            key = case['case_id']
            observed = runs['runs'][mode]['cases'][key]
            gold = {identity for identity in case['evidence_ids'] if identity.startswith('huatuo-')}
            trace = observed['retrieval'] or {}
            if gold:
                require(observed['searches'], f'Missing vector candidates for {mode}/{key}.')
                candidates = [item['chunk_id'] for item in observed['searches'][0]['candidates']]
                library_cases.append({'case_id': key, 'top10_gold_rank': first_gold_rank(candidates, gold),
                                      'gold_selected': bool(gold & set(trace['evidence_ids'])),
                                      'gold_cited': bool(gold & {item['evaluation_id'] for item in observed['citations']}),
                                      'correct': judged[key]['correct'], 'status': observed['status']})
            if mode == 'hybrid':
                graph_items.append({'case_id': key, 'mode': trace.get('used_mode') or 'document',
                                    'graph_selected': [item for item in trace.get('evidence_ids', [])
                                                       if item.startswith('graph-')],
                                    'graph_cited': [item['evaluation_id'] for item in observed['citations']
                                                    if item['evaluation_id'].startswith('graph-')]})
        retrieval_summary[mode] = {
            'case_count': len(library_cases),
            'gold_in_top10': sum(row['top10_gold_rank'] is not None for row in library_cases),
            'gold_selected': sum(row['gold_selected'] for row in library_cases),
            'gold_cited': sum(row['gold_cited'] for row in library_cases),
            'correct': sum(row['correct'] for row in library_cases),
            'cases': library_cases,
        }
    return {'retrieval': retrieval_summary, 'hybrid_routes': dict(Counter(item['mode'] for item in graph_items)),
            'graph_evidence_selected': sum(len(item['graph_selected']) for item in graph_items),
            'graph_evidence_cited': sum(len(item['graph_cited']) for item in graph_items), 'hybrid_cases': graph_items}


def query_variants(development, configuration):
    application = create_app()
    observations = []
    with running_api(application) as client:
        rag = application.state.rag_service
        require(asdict(rag.policy) == configuration['policy'], 'Retrieval policy differs from the archive.')
        require(rag.retriever.manifest['index_sha256'] == configuration['index_manifest']['index_sha256'],
                'Vector index differs from the archive.')
        tags = rag.generator.client.get('/api/tags').raise_for_status().json()['models']
        require(rag.generator.model == configuration['model'] and any(
            item['name'] == rag.generator.model and item['digest'] == configuration['model_digest'] for item in tags
        ), 'Local Ollama model differs from the archive.')
        for case in development:
            gold = set(case['evidence_ids'])
            live = run_rag_case(application, client, rag, 'vector', case, WORK_DIR, {}, {})
            require(live['searches'] and live['retrieval'], f"No conversational retrieval for {case['case_id']}.")
            sources = {'session': {'query': live['searches'][0]['query'],
                                   'top10_gold_rank': first_gold_rank(
                                       [item['chunk_id'] for item in live['searches'][0]['candidates']], gold),
                                   'selected_gold': sorted(gold & set(live['retrieval']['evidence_ids'])),
                                   'response_status': live['status']}}
            for label, query in (('raw', case['question']), ('annotated', case['standalone_question'])):
                hits = rag.retriever.search(query, rag.policy.candidates)
                selected = select_evidence(hits, rag.policy)
                sources[label] = {'query': query, 'top10_gold_rank': first_gold_rank([item.chunk_id for item in hits], gold),
                                  'selected_gold': sorted(gold & {item.chunk_id for item in selected})}
            observations.append({'case_id': case['case_id'], 'scenario': case['scenario'], 'variants': sources})
    return {'case_count': len(observations), 'cases': observations,
            'gold_selected': {label: sum(bool(item['variants'][label]['selected_gold']) for item in observations)
                              for label in ('raw', 'session', 'annotated')}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=EVAL_DIR / 'stage6_supplement.json')
    args = parser.parse_args()
    paths = {name: EVAL_DIR / name for name in ('stage6_rag.json', 'stage6_metrics.json')}
    archived, scores = (json.loads(path.read_text(encoding='utf-8')) for path in paths.values())
    hashes = frozen_hashes()
    require(archived['evaluation_sha256'] == hashes and scores['test_sha256'] == hashes['test.jsonl'],
            'Archived results use different evaluation inputs.')
    cases = list(read_jsonl(EVAL_DIR / 'test.jsonl'))
    dev = [case for case in read_jsonl(EVAL_DIR / 'dev.jsonl') if 'standalone_question' in case]
    result = {'recorded_at': datetime.now().astimezone().isoformat(timespec='seconds'), 'evaluation_sha256': hashes,
              'archives_sha256': {name: sha256(path) for name, path in paths.items()},
              'fixed_test_archive_analysis': archives(cases, archived, scores),
              'development_query_comparison': query_variants(dev, archived['rag_configuration'])}
    write_json(args.output, result)
    print(f'Supplementary results saved to {args.output}.', flush=True)


if __name__ == '__main__':
    main()
