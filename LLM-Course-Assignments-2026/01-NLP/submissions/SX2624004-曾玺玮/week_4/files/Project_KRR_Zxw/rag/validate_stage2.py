"""Validate the frozen evaluation sets, provenance and persisted Chroma index."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import numpy as np
from transformers import AutoTokenizer

from .build_index import MAX_TOKENS, MODEL_FILES, open_index
from .corpus import (
    CORPUS_NEAR_THRESHOLD, EVAL_DIR, EVAL_NEAR_THRESHOLD, SOURCE_FILE, SOURCE_SHA256,
    WORK_DIR, QuestionIndex, case_questions, config_path, evaluation_cases,
    evaluation_question_index, normalize, read_jsonl, sha256, write_json,
)
from .embedding import BgeEncoder, DEFAULT_THREADS, DIMENSION
from .prepare_corpus import prepare_record


SCENARIOS = {'single_turn', 'coreference', 'topic_switch', 'long_document',
             'insufficient_evidence', 'evidence_conflict', 'clarification'}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def verify_leakage_filter():
    questions = QuestionIndex(EVAL_NEAR_THRESHOLD)
    original = '医学百科资料中甲状腺功能检查有哪几个常见项目及用途'
    questions.add(original)
    questions.add('什么是远视？')
    require(questions.match('远视是什么？') == 'equivalent_intent', 'Equivalent-question control failed.')
    require(questions.match(original + '呢？') == 'near_question', 'Near-question control failed.')
    record = {'questions': [[original]], 'answers': ['这是一条只用于验证语料泄漏过滤是否执行的合成回答。']}
    _, reason = prepare_record(record, 1, questions)
    require(reason == 'evaluation_overlap', 'Held-out-question exclusion control failed.')


def verify_corpus(raw, records, chunks, cases, tokenizer):
    require(sha256(raw) == SOURCE_SHA256, 'Source file differs from the frozen dataset.')
    evaluation_questions = evaluation_question_index(cases)
    questions = QuestionIndex(CORPUS_NEAR_THRESHOLD)
    answers = set()
    expected_by_line = {}
    by_doc = defaultdict(list)
    for chunk in chunks.values():
        by_doc[chunk['metadata']['doc_id']].append(chunk)

    for record in records:
        source = record['source']
        aliases = record['question_aliases']
        require(source['line'] not in expected_by_line and source['url'], 'Duplicate or missing source location.')
        require(not any(evaluation_questions.match(alias) for alias in aliases), 'Corpus overlaps evaluation.')
        require(not any(questions.match(alias) for alias in aliases), 'Duplicate corpus question.')
        for alias in aliases:
            questions.add(alias)
        answer = normalize(record['answer'])
        require(answer and answer not in answers, 'Duplicate or empty corpus answer.')
        answers.add(answer)
        expected_by_line[source['line']] = record

        pieces = by_doc.pop(record['doc_id'])
        token_count = len(tokenizer.encode(record['text'], add_special_tokens=True, verbose=False))
        require((len(pieces) == 1) == (token_count <= MAX_TOKENS), 'Short QA or long document chunking mismatch.')
        position = 0
        for index, chunk in enumerate(pieces, 1):
            meta = chunk['metadata']
            start, end = meta['char_start'], meta['char_end']
            require(meta['chunk_index'] == index and 0 <= start < end <= len(record['text']), 'Invalid chunk range.')
            require(chunk['text'] == record['text'][start:end], 'Chunk does not match its source offsets.')
            require(not record['text'][position:start].strip(), 'Missing document text between chunks.')
            require(meta['source_line'] == source['line'] and meta['source_url'] == source['url']
                    and meta['source_answer_index'] == source['answer_index']
                    and meta['source_revision'] == source['revision'], 'Chunk provenance differs from the source.')
            require(meta['tokens'] <= MAX_TOKENS, 'Chunk is over the embedding token limit.')
            position = end
        require(not record['text'][position:].strip(), 'Missing document text after the final chunk.')
    require(not by_doc, 'Chunk refers to an unknown document.')

    audited = 0
    with raw.open('rb') as file:
        for line, row in enumerate(file, 1):
            if line not in expected_by_line:
                continue
            reconstructed, reason = prepare_record(json.loads(row), line, evaluation_questions)
            require(not reason and reconstructed == expected_by_line[line], f'Source row could not be reproduced: {line}')
            audited += 1
    require(audited == len(records) and audited >= 5000, 'Original record coverage is below the required minimum.')
    return audited


def verify_index(index_dir, manifest, chunks):
    collection = open_index(index_dir).get_collection(manifest['collection'], embedding_function=None)
    require(collection.metadata['index_sha256'] == manifest['index_sha256'], 'Collection identity mismatch.')
    data = collection.get(include=['documents', 'metadatas', 'embeddings'])
    require(collection.count() == len(chunks) and set(data['ids']) == set(chunks), 'Indexed chunk IDs differ.')
    vectors = np.asarray(data['embeddings'])
    require(vectors.shape == (len(chunks), DIMENSION), 'Wrong embedding count or dimensions.')
    require(np.isfinite(vectors).all() and np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-6), 'Invalid vectors.')
    for chunk_id, content, meta in zip(data['ids'], data['documents'], data['metadatas'], strict=True):
        require(content == chunks[chunk_id]['text'] and meta == chunks[chunk_id]['metadata'],
                f'Persisted evidence differs from the chunk manifest: {chunk_id}')
    return collection


def materialize_documents(work_dir, qwen_tokenizer):
    output = work_dir / 'eval_documents'
    output.mkdir(parents=True, exist_ok=True)
    documents = {}
    for spec in read_jsonl(EVAL_DIR / 'context_documents.jsonl'):
        doc_id = spec['document_id']
        require(re.fullmatch(r'evaldoc-(?:dev|test)-[a-z0-9-]+', doc_id) and doc_id not in documents,
                'Invalid or duplicate evaluation document ID.')
        evidence = spec['evidence_text']
        prefix = f"{spec['title']}\n\n"
        if spec['kind'] == 'long':
            rows = [f'培训附件 {i:04d}。虚构登记占位，仅记录材料目录顺序。' for i in range(1, 3601)]

            def render(n):
                position = {'start': 0, 'middle': n // 2, 'end': n}[spec['position']]
                return prefix + '\n'.join([*rows[:position], evidence, *rows[position:n]])

            low, high = 0, len(rows)
            while low < high:
                middle = (low + high) // 2
                if len(qwen_tokenizer.encode(render(middle), add_special_tokens=False, verbose=False)) < spec['target_tokens']:
                    low = middle + 1
                else:
                    high = middle
            text = render(low)
        else:
            require(spec['kind'] == 'excerpt', 'Unknown evaluation document type.')
            text = prefix + evidence
        tokens = len(qwen_tokenizer.encode(text, add_special_tokens=False, verbose=False))
        require(text.count(evidence) == 1, 'Evaluation evidence must appear once.')
        if spec['kind'] == 'long':
            require(32768 < tokens < 40000, 'Long fixture is outside the intended Qwen token range.')
        path = output / f'{doc_id}.txt'
        path.write_text(text, encoding='utf-8', newline='\n')
        documents[doc_id] = {
            'evidence_id': f'{doc_id}:p001', 'evidence_text': evidence, 'file': path.relative_to(work_dir).as_posix(),
            'sha256': sha256(path), 'qwen_input_tokens': tokens, 'position': spec.get('position'),
        }
    return documents


def verify_evaluation(cases, chunks, documents):
    counts = {}
    sources = {}
    case_ids = set()
    dev_questions = evaluation_question_index({'dev': cases['dev']})
    used_documents = set()
    for split, rows in cases.items():
        require({case['scenario'] for case in rows} == SCENARIOS, f'Missing required scenarios in {split}.')
        counts[split] = dict(Counter(case['scenario'] for case in rows))
        sources[split] = set()
        for case in rows:
            case_id = case['case_id']
            require(case_id.startswith(split + '-') and case_id not in case_ids, 'Invalid or duplicate case ID.')
            case_ids.add(case_id)
            require(case['question'] and case['reference_answer'], f'Missing evaluation text: {case_id}')
            if split == 'test':
                require(not any(dev_questions.match(question) for question in case_questions(case)),
                        f'Development and test questions overlap: {case_id}')
            if case['scenario'] in {'coreference', 'topic_switch', 'clarification'}:
                require(case.get('history'), f'Missing dialogue history: {case_id}')
            status = case['expected_status']
            require(status in {'answered', 'insufficient_evidence', 'needs_clarification'}, 'Unknown status.')
            if status == 'answered':
                require(case['evidence_ids'] and case.get('evidence_terms'), f'Missing gold evidence: {case_id}')
            else:
                require(case.get('missing_information'), f'Missing abstention rationale: {case_id}')
            allowed = {doc_id: documents[doc_id] for doc_id in case.get('context_document_ids', [])}
            require(all(doc_id.startswith(f'evaldoc-{split}-') for doc_id in allowed), 'Evaluation fixture crosses splits.')
            used_documents.update(allowed)
            evidence_texts = []
            for evidence in case['evidence_ids']:
                if evidence in chunks:
                    sources[split].add(chunks[evidence]['metadata']['doc_id'])
                    evidence_texts.append(chunks[evidence]['text'])
                else:
                    item = allowed[evidence.rsplit(':', 1)[0]]
                    require(evidence == item['evidence_id'], f'Unresolvable evidence ID: {evidence}')
                    evidence_texts.append(item['evidence_text'])
            if case['scenario'] == 'long_document':
                require(allowed and all(d['qwen_input_tokens'] > 32768 for d in allowed.values()), 'Missing long document.')
            if case['scenario'] == 'evidence_conflict':
                require(len(allowed) == len(evidence_texts) == 2, 'Missing competing evidence.')
            require(all(any(normalize(term) in normalize(text) for text in evidence_texts)
                        for term in case.get('evidence_terms', [])), f'Gold evidence does not support marked terms: {case_id}')
    require(not sources['dev'] & sources['test'], 'Development and test share corpus gold documents.')
    require(used_documents == set(documents), 'Evaluation fixture is not represented in any case.')
    return counts


def retrieval_smoke(collection, encoder, cases):
    probes = [case for case in cases['dev'] if case.get('retrieval_smoke')]
    require({case['retrieval_smoke'] for case in probes} == {'disease_alias', 'colloquial'}, 'Missing retrieval smoke types.')
    vectors = encoder.encode([case['question'] for case in probes], query=True)
    found = collection.query(query_embeddings=vectors, n_results=10, include=['distances', 'metadatas'])
    report = []
    for case, ids, distances, metadata in zip(probes, found['ids'], found['distances'], found['metadatas'], strict=True):
        rank = next((rank for rank, chunk_id in enumerate(ids, 1) if chunk_id in case['evidence_ids']), None)
        require(rank, f"Retrieval smoke missed the expected evidence in top 10: {case['case_id']} ({ids})")
        report.append({'case_id': case['case_id'], 'type': case['retrieval_smoke'], 'question': case['question'],
                       'expected_rank': rank, 'top3': [
                           {'chunk_id': chunk_id, 'title': meta['title'], 'distance': round(distance, 5)}
                           for chunk_id, meta, distance in zip(ids[:3], metadata[:3], distances[:3], strict=True)
                       ]})
    return report


def verify_rebuild(compare_dir, work_dir, manifest, chunks, original, encoder, cases, compare_index_dir=None):
    for filename in ('corpus.jsonl', 'corpus_manifest.json', 'chunks.jsonl', 'index_manifest.json'):
        require(sha256(compare_dir / filename) == sha256(work_dir / filename),
                f'Rebuilt file differs from the first build: {filename}')
    rebuilt = verify_index(compare_index_dir or compare_dir / 'chroma', manifest, chunks)
    ordered_ids = sorted(chunks)
    sampled_ids = ordered_ids[::max(1, len(ordered_ids) // 24)]
    previous = original.get(ids=sampled_ids, include=['embeddings'])
    repeated = rebuilt.get(ids=sampled_ids, include=['embeddings'])
    by_id = dict(zip(repeated['ids'], repeated['embeddings'], strict=True))
    require(all(np.allclose(vector, by_id[chunk_id], atol=1e-6)
                for chunk_id, vector in zip(previous['ids'], previous['embeddings'], strict=True)),
            'Rebuilt vector values differ on the deterministic sample.')
    return {'manifest_hashes_match': True, 'verified_chunks': len(chunks),
            'vector_samples_match': len(sampled_ids), 'retrieval_smoke': retrieval_smoke(rebuilt, encoder, cases)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir', type=Path, default=WORK_DIR)
    parser.add_argument('--raw', type=Path, default=WORK_DIR / 'raw' / SOURCE_FILE)
    parser.add_argument('--index-dir', type=Path, default=config_path('KRR_CHROMA_PATH', '.runtime/chroma'))
    parser.add_argument('--model-dir', type=Path,
                        default=config_path('KRR_EMBEDDING_DIR', '.runtime/embedding/bge-small-zh-v1.5'))
    parser.add_argument('--qwen-tokenizer', type=Path,
                        default=config_path('KRR_QWEN_TOKENIZER', '.runtime/embedding/qwen-tokenizer'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--compare-work-dir', type=Path, help='Verify an independent build with its own chroma directory.')
    parser.add_argument('--compare-index-dir', type=Path, help='Override the independent build’s Chroma directory.')
    parser.add_argument('--threads', type=int, default=DEFAULT_THREADS)
    args = parser.parse_args()
    if args.compare_index_dir and not args.compare_work_dir:
        parser.error('--compare-index-dir requires --compare-work-dir.')
    verify_leakage_filter()
    corpus_path = args.work_dir / 'corpus.jsonl'
    chunks_path = args.work_dir / 'chunks.jsonl'
    corpus = json.loads((args.work_dir / 'corpus_manifest.json').read_text(encoding='utf-8'))
    manifest = json.loads((args.work_dir / 'index_manifest.json').read_text(encoding='utf-8'))
    require(sha256(corpus_path) == corpus['corpus_sha256'] == manifest['corpus_sha256'], 'Corpus changed after indexing.')
    require(sha256(chunks_path) == manifest['chunks_sha256'], 'Chunk file changed after indexing.')
    require({name: sha256(args.model_dir / name) for name in MODEL_FILES} == manifest['embedding']['files_sha256'],
            'Embedding weights or tokenizer changed after indexing.')
    cases = evaluation_cases()
    require({f'{split}.jsonl': sha256(EVAL_DIR / f'{split}.jsonl') for split in cases} == corpus['evaluation_sha256'],
            'Evaluation questions changed after filtering the corpus.')
    records = list(read_jsonl(corpus_path))
    chunk_rows = list(read_jsonl(chunks_path))
    chunks = {chunk['chunk_id']: chunk for chunk in chunk_rows}
    require(len(chunks) == len(chunk_rows) == manifest['indexed_chunks'], 'Duplicate or missing chunk IDs.')
    encoder = BgeEncoder(args.model_dir, args.threads)
    audited = verify_corpus(args.raw, records, chunks, cases, encoder.tokenizer)
    collection = verify_index(args.index_dir, manifest, chunks)
    qwen = AutoTokenizer.from_pretrained(args.qwen_tokenizer, local_files_only=True)
    documents = materialize_documents(args.work_dir, qwen)
    counts = verify_evaluation(cases, chunks, documents)
    smoke = retrieval_smoke(collection, encoder, cases)
    output = args.output or (args.work_dir / 'stage2_validation.json')
    report = {
        'passed': True, 'audited_source_rows': audited, 'original_records': len(records),
        'chunks': len(chunks), 'dimension': DIMENSION, 'collection': manifest['collection'],
        'index_sha256': manifest['index_sha256'], 'source': corpus['source'],
        'embedding': manifest['embedding'], 'chunking': manifest['chunking'],
        'maximum_chunk_tokens': manifest['maximum_chunk_tokens'],
        'corpus_sha256': corpus['corpus_sha256'], 'chunks_sha256': manifest['chunks_sha256'],
        'filter_counts': {'evaluation_overlap': 0, **corpus['counts']}, 'topics': corpus['topics'],
        'leakage_checks': {'gold_documents_disjoint_between_splits': True,
                          'matching_questions_found_in_prepared_corpus': 0, 'synthetic_controls_passed': True},
        'evaluation_scenarios': counts,
        'evaluation_sha256': {f'{split}.jsonl': sha256(EVAL_DIR / f'{split}.jsonl') for split in cases}
        | {'context_documents.jsonl': sha256(EVAL_DIR / 'context_documents.jsonl')},
        'evaluation_only_documents': documents, 'retrieval_smoke': smoke,
    }
    if args.compare_work_dir:
        report['independent_rebuild'] = verify_rebuild(
            args.compare_work_dir, args.work_dir, manifest, chunks, collection, encoder, cases, args.compare_index_dir)
    write_json(output, report)
    print(f'Validated {audited} source rows, {len(chunks)} vectors, {sum(map(len, cases.values()))} eval cases.')
    for result in smoke:
        print(f"{result['case_id']}: expected evidence ranked {result['expected_rank']}/10")
    print(f'Validation saved to {output}')


if __name__ == '__main__':
    main()
