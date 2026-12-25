"""Run two interleaved six-turn development conversations through FastAPI."""

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path

from .api import create_app
from .corpus import EVAL_DIR, read_jsonl, sha256, write_json
from .evaluate import frozen_hashes
from .validate_stage3 import check_sources, require, running_api


FIXTURE = EVAL_DIR / 'stage6_multiturn_cases.jsonl'


def run_mode(client, mode, cases, gold):
    sessions = {}
    for name in ('A', 'B'):
        response = client.post('/api/sessions')
        require(response.status_code == 201, 'Could not open a fresh test session.')
        sessions[name] = response.json()['session_id']
    require(len(set(sessions.values())) == 2, 'Test session IDs must be distinct.')
    rows = []
    try:
        for case in sorted(cases, key=lambda item: (item['turn'], item['session'])):
            session_id = sessions[case['session']]
            payload = {'question': case['question'], 'session_id': session_id, 'mode': mode}
            response = client.post('/api/chat', json=payload)
            require(response.status_code == 200, f"HTTP {response.status_code} for {mode}: {case['session']}{case['turn']}.")
            body = response.json()
            trace = body['retrieval'] or {}
            require(body['session_id'] == session_id, 'Unexpected conversation state.')
            require(trace.get('fallback_reason') not in {'graph_unavailable', 'ner_unavailable'}, 'Retrieval dependency failed.')
            check_sources(client, body)

            cites = {item['chunk_id'] for item in body['citations']}
            expected_ids = gold.get(case.get('gold_from'), [])
            resolved = body['retrieval_question'] or ''
            checks = {'status': body['status'] == case['status']} if case['status'] else {}
            if case['status'] == 'answered':
                checks.update(topic=case['topic'] in resolved, gold_citation=bool(cites & set(expected_ids)))
            if case['status'] == 'needs_clarification':
                checks.update(no_citation=not cites)
            rows.append({**case, 'expected_evidence': expected_ids, 'checks': checks,
                         'passed': all(checks.values()) if checks else None, 'observed': body})
            print(f"{mode} {case['session']}{case['turn']} {body['status']} {rows[-1]['passed']}", flush=True)
    finally:
        for session_id in sessions.values():
            client.delete(f'/api/sessions/{session_id}')

    graded = [row for row in rows if row['passed'] is not None]
    total = Counter(row['scenario'] for row in graded)
    passed = Counter(row['scenario'] for row in graded if row['passed'])
    return {'session_count': len(sessions), 'sent_turns': len(rows), 'scored_turns': len(graded),
            'passed_turns': sum(passed.values()), 'per_scenario': {key: {'passed': passed[key], 'total': count}
                                                                  for key, count in total.items()},
            'turns': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=EVAL_DIR / 'stage6_multiturn.json')
    args = parser.parse_args()
    hashes = frozen_hashes()
    cases = list(read_jsonl(FIXTURE))
    require(len(cases) == 12 and {(row['session'], row['turn']) for row in cases}
            == {(name, turn) for name in ('A', 'B') for turn in range(1, 7)}, 'Invalid development dialogue fixture.')
    gold = {row['case_id']: row['evidence_ids'] for row in read_jsonl(EVAL_DIR / 'dev.jsonl')}
    require(all(gold.get(case.get('gold_from')) for case in cases if case['status'] == 'answered'),
            'A grounded answer fixture has no reference evidence.')
    archived = json.loads((EVAL_DIR / 'stage6_rag.json').read_text(encoding='utf-8'))['rag_configuration']
    application = create_app()
    with running_api(application) as client:
        rag = application.state.rag_service
        require(rag.generator.model == archived['model']
                and rag.retriever.manifest['index_sha256'] == archived['index_manifest']['index_sha256'],
                'Development regression uses a different model or index.')
        runs = {mode: run_mode(client, mode, cases, gold) for mode in ('vector', 'hybrid')}
    write_json(args.output, {'recorded_at': datetime.now().astimezone().isoformat(timespec='seconds'),
                             'fixture_sha256': sha256(FIXTURE), 'development_sha256': hashes['dev.jsonl'],
                             'model': archived['model'], 'runs': runs})
    print(f'Extended dialogue results saved to {args.output}.', flush=True)


if __name__ == '__main__':
    main()
