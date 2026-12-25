"""Link local NER spans to graph nodes and read source-backed Neo4j edges."""

from dataclasses import dataclass
from functools import cached_property
import json
import re

from neo4j import GraphDatabase, Query, READ_ACCESS
from neo4j.exceptions import DriverError, Neo4jError

from .corpus import PROJECT_DIR, sha256
from .ner import EntityRecognizer
from .retrieval import Passage


GRAPH_DIR = PROJECT_DIR / 'data_import' / 'graph_data'
GRAPH_PREFIX = 'graph-'
RELATIONS = {
    'acompany_with': ('rels_acompany.json', 'diseases', '伴随疾病', r'并发|伴随|伴发|合并'),
    'cure_department': ('rels_category.json', 'departments', '就诊科室', r'科室|挂.{0,5}科|门诊|哪.{0,3}科'),
    'need_check': ('rels_check.json', 'checks', '相关检查', r'检查|检验|检测|化验|筛查'),
    'has_common_drug': ('rels_commonddrug.json', 'drugs', '用药关联', r'用药|药名|药品|药物|常用药|胶囊|软膏|乳膏'),
    'has_symptom': ('rels_symptom.json', 'symptom', '相关症状', r'症状|表现|体征'),
}
ALIASES = {'甲真菌病': '灰指甲'}  # 中国疾控中心甲真菌病科普，别名用于检索路由。
NER_LABEL = {'diseases': 'diseases', 'drugs': 'drugs', 'symptoms': 'symptom'}
MAX_ENTITIES = 4
PER_ENTITY = 2
ONE_HOP = """
UNWIND $entities AS entity
MATCH (n {name: entity.name})
WHERE entity.label IN labels(n)
CALL (n) {
    MATCH (n)-[edge]-(neighbor)
    WHERE type(edge) IN $relations
    WITH edge, neighbor, neighbor.name IN $preferred AS preferred
    ORDER BY preferred DESC, neighbor.name, type(edge)
    LIMIT $per_entity
    RETURN startNode(edge).name AS subject, type(edge) AS relation, endNode(edge).name AS object
}
RETURN entity.name AS focus, subject, relation, object
"""


class GraphUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class Entity:
    text: str
    name: str
    label: str
    begin: int
    end: int
    matched_by: str


@dataclass(frozen=True)
class Edge:
    subject: str
    relation: str
    object: str
    file: str
    row: int
    revision: str

    @property
    def chunk_id(self):
        return f'{GRAPH_PREFIX}{self.relation}-{self.row:06}'

    def passage(self):
        label = RELATIONS[self.relation][2]
        text = f'图谱记录显示，{self.subject}与{self.object}存在{label}关系。'
        return Passage(self.chunk_id, text, {
            'doc_id': self.file, 'title': f'{self.subject} · {label} · {self.object}',
            'source_type': 'graph', 'source_url': '', 'source_revision': self.revision,
            'source_split': 'graph', 'source_file': self.file, 'source_line': self.row,
            'source_answer_index': 1, 'source_license': '项目图谱数据',
            'char_start': 0, 'char_end': len(text), 'paragraph_start': self.row, 'paragraph_end': self.row,
        })


class GraphCatalog:
    def __init__(self, directory):
        self.nodes = {}
        self.edges = {}
        self.sources = {}
        for relation, (file, object_label, _, _) in RELATIONS.items():
            path = directory / file
            revision = sha256(path)
            rows = json.loads(path.read_text(encoding='utf-8'))
            for row, (subject, kind, object_name) in enumerate(rows, 1):
                if kind != relation:
                    raise ValueError('The graph relation type does not match its source file.')
                self.nodes.setdefault(subject, set()).add('diseases')
                self.nodes.setdefault(object_name, set()).add(object_label)
                key = (subject, kind, object_name)
                if key not in self.edges:
                    edge = Edge(subject, kind, object_name, file, row, revision)
                    self.edges[key] = edge
                    self.sources[edge.chunk_id] = edge

    def link(self, question, spans):
        candidates = []
        for span in spans:
            label = NER_LABEL[span.kind]
            if label in self.nodes.get(span.text, ()):
                candidates.append(Entity(span.text, span.text, label, span.begin, span.end, 'ner'))
        for matched, name in (*((key, key) for key in self.nodes if len(key) >= 2), *ALIASES.items()):
            if matched not in question:
                continue
            if not (labels := self.nodes.get(name)):
                continue
            for match in re.finditer(re.escape(matched), question):
                for label in sorted(labels):
                    method = 'alias' if matched != name else 'exact'
                    candidates.append(Entity(match.group(), name, label, match.start(), match.end(), method))
        chosen = []
        for entity in sorted(candidates, key=lambda item: (-(item.end - item.begin), item.begin, item.matched_by != 'ner')):
            if any(old.name == entity.name or (old.begin < entity.end and entity.begin < old.end) for old in chosen):
                continue
            chosen.append(entity)
            if len(chosen) == MAX_ENTITIES:
                break
        return sorted(chosen, key=lambda item: item.begin)


class GraphRetriever:
    def __init__(self, settings, recognizer=None, directory=GRAPH_DIR):
        self.settings = settings
        self.recognizer = recognizer or EntityRecognizer()
        self.directory = directory

    @cached_property
    def catalog(self):
        try:
            return GraphCatalog(self.directory)
        except (OSError, ValueError) as exc:
            raise GraphUnavailable('Graph source files could not be loaded.') from exc

    @cached_property
    def driver(self):
        auth = (self.settings.get('KRR_NEO4J_USER') or 'neo4j', self.settings.get('KRR_NEO4J_PASSWORD'))
        if not auth[1]:
            raise GraphUnavailable('The graph credentials are missing.')
        host = self.settings.get('KRR_NEO4J_HOST') or '127.0.0.1'
        port = self.settings.get('KRR_NEO4J_PORT') or '7687'
        return GraphDatabase.driver(f'bolt://{host}:{port}', auth=auth, connection_timeout=2,
                                    connection_acquisition_timeout=3, max_transaction_retry_time=0)

    def close(self):
        if driver := self.__dict__.get('driver'):
            driver.close()

    def entities(self, question):
        spans = self.recognizer.extract(question)
        return spans, self.catalog.link(question, spans)

    def search(self, question, entities):
        labels = {entity.label for entity in entities} - {'diseases'}
        kinds = [kind for kind, (_, label, _, cue) in RELATIONS.items() if label in labels or re.search(cue, question)]
        if not kinds and not any(entity.matched_by == 'alias' for entity in entities):
            return []
        names = [entity.name for entity in entities]
        subjects = [entity for entity in entities if entity.label in {'diseases', 'drugs', 'symptom', 'checks'}]
        if not subjects:
            return []
        try:
            with self.driver.session(database='neo4j', default_access_mode=READ_ACCESS) as session:
                rows = session.run(Query(ONE_HOP, timeout=2), entities=[
                    {'name': entity.name, 'label': entity.label} for entity in subjects
                ], relations=kinds, preferred=names, per_entity=PER_ENTITY).data()
        except (DriverError, Neo4jError, OSError, ValueError) as exc:
            raise GraphUnavailable('Neo4j did not complete the read query.') from exc
        edges = {}
        for row in rows:
            key = (row['subject'], row['relation'], row['object'])
            if key in self.catalog.edges:
                edges[key] = self.catalog.edges[key]
        result = list(edges.values())
        if re.search(r'是否|有没有|有无|共同|都关联', question):
            exact_pair = [edge for edge in result if edge.subject in names and edge.object in names]
            if exact_pair:
                return exact_pair
        return result

    def get(self, chunk_id):
        edge = self.catalog.sources.get(chunk_id)
        return edge.passage() if edge else None
