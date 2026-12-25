"""Score audited test responses and emit machine-readable metric denominators."""

import argparse
import json
from pathlib import Path
from statistics import median

from .corpus import EVAL_DIR, read_jsonl, sha256, write_json
from .evaluate import MODES, frozen_hashes
from .validate_stage3 import require


STATUSES = {'answered', 'insufficient_evidence', 'needs_clarification'}
GROUPS = {
    'single_turn': {'single_turn'},
    'multi_turn': {'coreference', 'topic_switch'},
    'long_document': {'long_document'},
    'unanswerable': {'insufficient_evidence', 'evidence_conflict', 'clarification'},
    'common_single_turn': {'single_turn', 'insufficient_evidence'},
}


def fraction(numerator, denominator):
    return {'numerator': numerator, 'denominator': denominator, 'value': numerator / denominator if denominator else None}


def load_experiment(paths):
    runs = {}
    common_configuration = None
    hashes = frozen_hashes()
    for path in paths:
        result = json.loads(path.read_text(encoding='utf-8'))
        require(result['evaluation_sha256'] == hashes, f'Frozen inputs differ in {path.name}.')
        if any(mode != 'legacy' for mode in result['runs']):
            configuration = result['rag_configuration']
            require(common_configuration is None or configuration == common_configuration,
                    'The two RAG modes must use the same configuration.')
            common_configuration = configuration
        for mode, run in result['runs'].items():
            require(mode in MODES and mode not in runs, f'Unexpected or duplicate run {mode}.')
            runs[mode] = run
    require(set(runs) == set(MODES), 'All three runs are needed.')
    return runs


def score_cases(mode, cases, run, judgments):
    require(set(run['cases']) == set(cases), f'{mode} tested a different case set.')
    rows = []
    for key, fixture in cases.items():
        response = run['cases'][key]
        if mode == 'legacy' and fixture.get('context_document_ids'):
            require((mode, key) not in judgments, 'Document-dependent baseline cases are not graded.')
            rows.append({'case_id': key, 'scenario': fixture['scenario'], 'applicable': False,
                         'reason': 'legacy_has_no_document_input'})
            continue
        audit = judgments[mode, key]
        status = audit.get('legacy_status') if mode == 'legacy' else response['status']
        require(status in STATUSES and type(audit['correct']) is bool, f'Missing assessment for {mode}/{key}.')
        require(not audit['correct'] or status == fixture['expected_status'], f'Correct verdict conflicts with {mode}/{key} status.')
        require(all(assertion['text'] and assertion['note'] and type(assertion['supported']) is bool
                    for assertion in audit['assertions']), f'Incomplete claim audit for {mode}/{key}.')
        actual = {item['evaluation_id'] for item in response['citations']} if mode != 'legacy' else set()
        gold = set(fixture['evidence_ids'])
        rows.append({'case_id': key, 'scenario': fixture['scenario'], 'applicable': True,
                     'correct': audit['correct'], 'status': status, 'expected_status': fixture['expected_status'],
                     'citation_tp': len(actual & gold), 'citation_fp': len(actual - gold), 'citation_fn': len(gold - actual),
                     'citation_ids': sorted(actual) if mode != 'legacy' else None, 'gold_ids': sorted(gold),
                     'audited_claims': len(audit['assertions']),
                     'unsupported_claims': sum(not assertion['supported'] for assertion in audit['assertions']),
                     'seconds': response['seconds'], 'rationale': audit['rationale']})
    return rows


def aggregate(rows, mode):
    total = len(rows)
    rows = [row for row in rows if row['applicable']]
    n = len(rows)
    citation = None
    if mode != 'legacy':
        tp = sum(row['citation_tp'] for row in rows)
        fp = sum(row['citation_fp'] for row in rows)
        fn = sum(row['citation_fn'] for row in rows)
        citation = {'precision': fraction(tp, tp + fp), 'recall': fraction(tp, tp + fn), 'f1': fraction(2 * tp, 2 * tp + fp + fn)}
    refused = [row for row in rows if row['status'] == 'insufficient_evidence']
    expected_refused = [row for row in rows if row['expected_status'] == 'insufficient_evidence']
    correct_refused = sum(row['expected_status'] == 'insufficient_evidence' for row in refused)
    return {'total_n': total, 'applicable_n': n,
            'accuracy': fraction(sum(row['correct'] for row in rows), n),
            'coverage': fraction(sum(row['status'] == 'answered' for row in rows), n),
            'hallucination': fraction(sum(row['unsupported_claims'] for row in rows), sum(row['audited_claims'] for row in rows)),
            'citation': citation,
            'refusal_precision': fraction(correct_refused, len(refused)),
            'refusal_recall': fraction(correct_refused, len(expected_refused)),
            'latency_median_seconds': round(median(row['seconds'] for row in rows), 3) if rows else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, nargs='+', required=True)
    parser.add_argument('--audit', type=Path, default=EVAL_DIR / 'stage6_audit.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    runs = load_experiment(args.runs)
    audit = json.loads(args.audit.read_text(encoding='utf-8'))
    require(audit['runs_sha256'] == {path.name: sha256(path) for path in args.runs}, 'Audit is tied to different response files.')
    judgments = {(entry['mode'], entry['case_id']): entry for entry in audit['judgments']}
    require(len(judgments) == len(audit['judgments']), 'Duplicate audit row.')
    cases = {case['case_id']: case for case in read_jsonl(EVAL_DIR / 'test.jsonl')}
    expected = {(mode, key) for mode in MODES for key, case in cases.items()
                if mode != 'legacy' or not case.get('context_document_ids')}
    require(set(judgments) == expected, 'Audit coverage differs from the evaluated records.')
    summary = {'test_sha256': sha256(EVAL_DIR / 'test.jsonl'), 'audit_sha256': sha256(args.audit), 'modes': {}}
    for mode in MODES:
        rows = score_cases(mode, cases, runs[mode], judgments)
        summary['modes'][mode] = {'overall': aggregate(rows, mode), 'groups': {
            name: aggregate([row for row in rows if row['scenario'] in scenarios], mode)
            for name, scenarios in GROUPS.items()
        }, 'cases': rows}
    write_json(args.output, summary)


if __name__ == '__main__':
    main()
