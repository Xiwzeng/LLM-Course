"""Shared paths, provenance and question matching for the medical corpus."""

from collections import Counter, defaultdict
from hashlib import file_digest
import json
from pathlib import Path
import re
import unicodedata

from dotenv import dotenv_values


PROJECT_DIR = Path(__file__).resolve().parents[1]
KRR_DIR = PROJECT_DIR.parent
WORK_DIR = KRR_DIR / '.runtime' / 'medical-corpus'
EVAL_DIR = PROJECT_DIR / 'rag' / 'evaluation'
DATASET = 'FreedomIntelligence/huatuo_encyclopedia_qa'
REVISION = '2989899dd5bed83cf9bd17cf9fff9889705436e2'
SOURCE_FILE = 'train_datasets.jsonl'
SOURCE_SHA256 = 'd89c034a924b63c66f94e3a920b9872ed1a609d66d8ad79d8f747374521e9285'
SOURCE_PAGE = f'https://huggingface.co/datasets/{DATASET}/blob/{REVISION}/{SOURCE_FILE}'
DOWNLOAD_URL = f'https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{SOURCE_FILE}'

SEED = 20261118
TOPIC_QUOTAS = {'concepts': 1700, 'symptoms': 2000, 'checks': 1200, 'departments': 400}
CORPUS_NEAR_THRESHOLD = 0.83
EVAL_NEAR_THRESHOLD = 0.78
INTENT_SUFFIXES = {
    'concept': r'(?:是?什么意思|是什么病|是什么|是怎么回事|的定义|的概念)$',
    'symptom': r'(?:有什么症状|有哪些症状|有何表现|的症状及体征|的症状表现|的临床表现|的症状|的表现)(?:是什么|有哪些|是什么样的)?$',
    'department': r'(?:应该|需要|要|可以)?(?:去)?(?:挂|看|就诊)?(?:哪个|哪一|什么)科(?:室)?$',
}
FILLER_PREFIX = re.compile(r'^(?:问|您好|你好|请问|请描述|请解释|想了解|想知道)+')


def config_path(name, default):
    values = dotenv_values(KRR_DIR / '.env')
    return (KRR_DIR / (values.get(name) or default)).resolve()


def sha256(path):
    with path.open('rb') as file:
        return file_digest(file, 'sha256').hexdigest()


def read_jsonl(path):
    with path.open(encoding='utf-8') as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='\n') as file:
        for item in items:
            file.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + '\n')
    temporary.replace(path)


def write_json(path, item):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(item, ensure_ascii=False, sort_keys=True, indent=2) + '\n',
                         encoding='utf-8', newline='\n')
    temporary.replace(path)


def doc_id_for_line(line):
    return f'huatuo-{REVISION[:12]}-train-{line:06d}'


def normalize(text):
    text = unicodedata.normalize('NFKC', text).casefold()
    return ''.join(char for char in text if char.isalnum())


def intent_key(normalized):
    value = FILLER_PREFIX.sub('', normalized)
    if value.startswith(('什么是', '何谓')):
        value = re.sub(r'^(?:什么是|何谓)', '', value)
        if len(value) >= 2:
            return ('concept', value)
    for intent, suffix in INTENT_SUFFIXES.items():
        subject = re.sub(suffix, '', value).removesuffix('的')
        if len(subject) >= 2 and subject != value:
            return (intent, subject)
    return None


def trigrams(text):
    return {text[index:index + 3] for index in range(len(text) - 2)}


class QuestionIndex:
    """Match normalized questions, simple equivalent intents and lexical near duplicates."""

    def __init__(self, threshold):
        self.threshold = threshold
        self.exact = set()
        self.intents = set()
        self.postings = defaultdict(list)
        self.sizes = {}

    def add(self, question):
        value = normalize(question)
        if not value or value in self.exact:
            return
        self.exact.add(value)
        if key := intent_key(value):
            self.intents.add(key)
        if len(value) >= 6:
            grams = trigrams(value)
            self.sizes[value] = len(grams)
            for gram in grams:
                self.postings[gram].append(value)

    def match(self, question):
        value = normalize(question)
        if value in self.exact:
            return 'exact_question'
        if intent_key(value) in self.intents:
            return 'equivalent_intent'
        if len(value) >= 6:
            grams = trigrams(value)
            overlap = Counter(candidate for gram in grams for candidate in self.postings.get(gram, ()))
            for candidate, shared in overlap.items():
                if shared / (len(grams) + self.sizes[candidate] - shared) >= self.threshold:
                    return 'near_question'
        return None


def evaluation_cases(directory=EVAL_DIR):
    return {split: list(read_jsonl(directory / f'{split}.jsonl')) for split in ('dev', 'test')}


def case_questions(case):
    yield case['question']
    if case.get('standalone_question'):
        yield case['standalone_question']
    for turn in case.get('history', []):
        if turn['role'] == 'user':
            yield turn['content']


def evaluation_question_index(cases):
    index = QuestionIndex(EVAL_NEAR_THRESHOLD)
    for split in cases.values():
        for case in split:
            for question in case_questions(case):
                index.add(question)
    return index
