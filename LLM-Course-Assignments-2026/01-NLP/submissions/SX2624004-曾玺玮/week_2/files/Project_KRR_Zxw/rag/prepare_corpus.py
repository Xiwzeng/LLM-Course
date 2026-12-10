"""Clean and sample the pinned Huatuo encyclopedia train split."""

import argparse
from collections import Counter
from hashlib import sha256
import heapq
from html import unescape
import json
from pathlib import Path
import re
import unicodedata

from .corpus import (
    CORPUS_NEAR_THRESHOLD, DATASET, DOWNLOAD_URL, EVAL_DIR, EVAL_NEAR_THRESHOLD, REVISION,
    SEED, SOURCE_FILE, SOURCE_PAGE, SOURCE_SHA256, TOPIC_QUOTAS, WORK_DIR, QuestionIndex,
    doc_id_for_line, evaluation_cases, evaluation_question_index, normalize, sha256 as file_sha256,
    write_json, write_jsonl,
)


TOPICS = {
    'departments': re.compile(r'(?:挂|看|就诊).{0,4}(?:哪[个一]?|什么).{0,3}(?:科|门诊)|(?:哪[个一]|什么)科(?:室)?[？?]?$|就诊科室'),
    'symptoms': re.compile(r'症状|体征|临床表现|哪[些种].{0,2}表现|什么表现|什么征兆'),
    'checks': re.compile(r'检查|化验|检测|诊断依据|诊断标准|筛查|超声|验光|血常规|糖化血红蛋白|肺功能|骨密度|鉴别诊断'),
    'concepts': re.compile(r'是什么|什么是|定义|概念|何谓|是怎么回事|什么意思|属于什么|是何种|的诊断'),
}
OUT_OF_SCOPE = re.compile(
    r'用法|用量|剂量|怎么吃|吃什么|吃几|治疗|怎么治|如何治|怎么用药|用什么药|药物|手术|护理|食疗|饮食|'
    r'预防|能治[好吗愈]|哪里买|多少钱|哪家医院|医院排名|哪里好|电话号码|招聘'
)
UNSUITABLE_TEXT = re.compile(
    r'扫码|关注公众号|加微信|私信我|点击链接|联系我们|https?://|www\.|'
    r'(?<!\d)1[3-9]\d{9}(?!\d)|[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}|'
    r'病毒(?:分离|培养|扩增|增殖|重组|转染)|感染性克隆|动物攻毒|病原体(?:培养|扩增|分离)|'
    r'病毒.{0,16}(?:组织培养系统|细胞培养系统)|'
    r'(?:接种于|接种到|培养于|孵育于).{0,20}(?:细胞|培养基|鸡胚)|'
    r'(?:每[日天次]|一[日天次])(?:服用|口服|静注|注射)?\s*\d+(?:\.\d+)?\s*(?:mg|g|毫克|克|片|粒)',
    re.IGNORECASE,
)
HAN = re.compile(r'[\u3400-\u9fff]')
TAG_BREAK = re.compile(r'</?(?:br|p|div|li|h[1-6])\b[^>]*>', re.IGNORECASE)
TAG = re.compile(r'</?[a-zA-Z][^>\r\n]*>')
SPACE = re.compile(r'[^\S\n]+')
ANSWER_MIN = 24
DEPARTMENT_MIN = 8
ANSWER_MAX = 1600
QUESTION_MAX = 128


def flatten(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from flatten(item)


def clean(text):
    text = unicodedata.normalize('NFKC', unescape(text)).replace('\r\n', '\n').replace('\r', '\n')
    text = TAG.sub('', TAG_BREAK.sub('\n', text))
    text = text.translate({0x200B: None, 0x200C: None, 0x200D: None, 0xFEFF: None, 0xFFFD: None})
    lines = [SPACE.sub(' ', line).strip() for line in text.split('\n')]
    return re.sub(r'\n{3,}', '\n\n', '\n'.join(lines)).strip()


def prepare_record(row, line, eval_questions):
    questions = list(dict.fromkeys(text for raw in flatten(row.get('questions')) if (text := clean(raw))))
    answers = list(flatten(row.get('answers')))
    if not questions or not answers:
        return None, 'missing_fields'
    title = questions[0]
    if not 5 <= len(title) <= QUESTION_MAX or not HAN.search(title) or UNSUITABLE_TEXT.search(title):
        return None, 'invalid_question'
    topic = next((name for name, pattern in TOPICS.items() if pattern.search(title)), None)
    if not topic or OUT_OF_SCOPE.search(title):
        return None, 'outside_scope'
    if any(eval_questions.match(question) for question in questions):
        return None, 'evaluation_overlap'
    minimum = DEPARTMENT_MIN if topic == 'departments' else ANSWER_MIN
    for answer_index, raw_answer in enumerate(answers, 1):
        answer = clean(raw_answer)
        enough_zh = len(HAN.findall(answer)) >= min(8, minimum)
        if minimum <= len(answer) <= ANSWER_MAX and enough_zh and not UNSUITABLE_TEXT.search(answer):
            if normalize(answer) != normalize(title):
                break
    else:
        return None, 'invalid_answer'

    return {
        'doc_id': doc_id_for_line(line),
        'title': title,
        'question_aliases': questions,
        'answer': answer,
        'text': f'{title}\n\n{answer}',
        'topic': topic,
        'source': {
            'dataset': DATASET, 'revision': REVISION, 'split': 'train',
            'file': SOURCE_FILE, 'line': line, 'answer_index': answer_index,
            'url': SOURCE_PAGE, 'license': 'Apache-2.0',
        },
    }, None


def select_records(raw, cases):
    eval_questions = evaluation_question_index(cases)
    anchor_ids = {
        evidence_id.rsplit(':', 1)[0]
        for split in cases.values() for case in split
        for evidence_id in case['evidence_ids'] if evidence_id.startswith('huatuo-')
    }
    counts = Counter()
    topics = Counter()
    pools = {topic: [] for topic in TOPIC_QUOTAS}
    anchors = {}
    digest = sha256()
    with raw.open('rb') as file:
        for line, data in enumerate(file, 1):
            digest.update(data)
            counts['source_rows'] += 1
            try:
                row = json.loads(data)
            except (json.JSONDecodeError, UnicodeDecodeError):
                counts['malformed_json'] += 1
                continue
            record, reason = prepare_record(row, line, eval_questions)
            if reason:
                counts[reason] += 1
                continue
            counts['eligible_rows'] += 1
            topic = record['topic']
            if record['doc_id'] in anchor_ids:
                anchors[record['doc_id']] = record
                continue
            rank = int.from_bytes(sha256(f'{SEED}:{line}'.encode()).digest()[:8], 'big')
            candidate = (-rank, -line, record)
            pool = pools[topic]
            pool_limit = max(800, 3 * TOPIC_QUOTAS[topic])
            if len(pool) < pool_limit:
                heapq.heappush(pool, candidate)
            elif candidate > pool[0]:
                heapq.heapreplace(pool, candidate)

    if digest.hexdigest() != SOURCE_SHA256:
        raise ValueError(f'The raw file does not match the pinned revision {REVISION}.')
    if missing := anchor_ids.difference(anchors):
        raise ValueError(f'Gold source rows did not pass corpus filtering: {sorted(missing)}')
    counts['pool_rows'] = sum(map(len, pools.values())) + len(anchors)
    counts['eligible_outside_pool'] = counts['eligible_rows'] - counts['pool_rows']

    kept = []
    seen_questions = QuestionIndex(CORPUS_NEAR_THRESHOLD)
    seen_answers = set()
    candidates = [*anchors.values(), *(item[2] for pool in pools.values() for item in sorted(pool, reverse=True))]
    for record in candidates:
        if topics[record['topic']] == TOPIC_QUOTAS[record['topic']]:
            counts['topic_quota_reached'] += 1
            continue
        reason = next((found for question in record['question_aliases']
                       if (found := seen_questions.match(question))), None)
        answer_key = normalize(record['answer'])
        if reason or answer_key in seen_answers:
            counts[reason or 'duplicate_answer'] += 1
            continue
        for question in record['question_aliases']:
            seen_questions.add(question)
        seen_answers.add(answer_key)
        topics[record['topic']] += 1
        kept.append(record)

    kept_ids = {record['doc_id'] for record in kept}
    if anchor_ids - kept_ids:
        raise ValueError(f'Gold source rows were duplicates: {sorted(anchor_ids - kept_ids)}')
    if dict(topics) != TOPIC_QUOTAS or len(kept) < 5000:
        raise ValueError(f'Insufficient corpus coverage after deduplication: {dict(topics)}')
    counts['kept_records'] = len(kept)
    return sorted(kept, key=lambda item: item['source']['line']), counts, topics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, default=WORK_DIR / 'raw' / SOURCE_FILE)
    parser.add_argument('--output-dir', type=Path, default=WORK_DIR)
    args = parser.parse_args()
    cases = evaluation_cases()
    records, counts, topics = select_records(args.raw, cases)
    corpus = args.output_dir / 'corpus.jsonl'
    write_jsonl(corpus, records)
    manifest = {
        'source': {'dataset': DATASET, 'revision': REVISION, 'split': 'train', 'file': SOURCE_FILE,
                   'url': DOWNLOAD_URL, 'sha256': SOURCE_SHA256, 'license': 'Apache-2.0'},
        'corpus_sha256': file_sha256(corpus),
        'evaluation_sha256': {f'{split}.jsonl': file_sha256(EVAL_DIR / f'{split}.jsonl') for split in cases},
        'selection': {'seed': SEED, 'topic_quotas': TOPIC_QUOTAS, 'answer_min': ANSWER_MIN,
                      'department_min': DEPARTMENT_MIN, 'answer_max': ANSWER_MAX,
                      'question_max': QUESTION_MAX, 'eval_trigram_jaccard': EVAL_NEAR_THRESHOLD,
                      'corpus_trigram_jaccard': CORPUS_NEAR_THRESHOLD,
                      'topic_patterns': {name: rule.pattern for name, rule in TOPICS.items()},
                      'excluded_question_pattern': OUT_OF_SCOPE.pattern,
                      'excluded_text_pattern': UNSUITABLE_TEXT.pattern,
                      'sampling': 'Reserve eligible evidence records, then sample by SHA-256(seed:source line).'},
        'counts': dict(counts),
        'topics': dict(topics),
    }
    write_json(args.output_dir / 'corpus_manifest.json', manifest)
    print(f'Wrote {len(records)} original records to {corpus}', flush=True)


if __name__ == '__main__':
    main()
