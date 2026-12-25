"""Add graph-backed evidence and bounded query expansion to vector recall."""

from dataclasses import replace
from typing import Literal

from pydantic import BaseModel, Field

from .corpus import normalize
from .graph_retrieval import Edge, Entity, GraphUnavailable, RELATIONS
from .ner import MAX_NER_CHARS, Mention, NerUnavailable
from .retrieval import IndexUnavailable, QueryTooLong, select_evidence


Mode = Literal['vector', 'hybrid']


class RetrievalTrace(BaseModel):
    requested_mode: Mode
    used_mode: Mode = 'vector'
    fallback_reason: str | None = None
    ner_spans: list[Mention] = Field(default_factory=list)
    entities: list[Entity] = Field(default_factory=list)
    expanded_queries: list[str] = Field(default_factory=list)
    generation_question: str | None = None
    edges: list[Edge] = Field(default_factory=list)
    vector_evidence_ids: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)


def vector_trace(mode, evidence):
    ids = [passage.chunk_id for passage in evidence]
    return RetrievalTrace(requested_mode=mode, vector_evidence_ids=ids, evidence_ids=ids)


def canonicalize(question, entities):
    replacements = {entity.text: entity.name for entity in entities if entity.text != entity.name}
    for alias, canonical in replacements.items():
        question = question.replace(alias, canonical)
    return question


def expand(question, entities, edges):
    question = canonicalize(question, entities)
    terms = dict.fromkeys([*(entity.name for entity in entities), *(RELATIONS[edge.relation][2] for edge in edges)])
    return f"{question} 检索词：{'、'.join(terms)}"


def merge_evidence(groups, policy):
    selected = []
    ids, texts = set(), set()
    tokens = 0
    for group in groups:
        for passage in group:
            key = normalize(passage.text)
            size = passage.metadata['tokens']
            if passage.chunk_id in ids or key in texts or tokens + size > policy.evidence_tokens:
                continue
            selected.append(passage)
            ids.add(passage.chunk_id)
            texts.add(key)
            tokens += size
            if len(selected) == policy.max_passages:
                return selected
    return selected


class HybridRetriever:
    def __init__(self, graph):
        self.graph = graph

    def select(self, question, vector, policy, base):
        trace = vector_trace('hybrid', base)
        if len(question) > MAX_NER_CHARS:
            trace.fallback_reason = 'question_too_long_for_ner'
            return base, trace
        try:
            trace.ner_spans, trace.entities = self.graph.entities(question)
            if not trace.entities:
                trace.fallback_reason = 'no_linked_entity'
                return base, trace
            trace.edges = self.graph.search(question, trace.entities)
        except NerUnavailable:
            trace.fallback_reason = 'ner_unavailable'
            return base, trace
        except GraphUnavailable:
            trace.fallback_reason = 'graph_unavailable'
            return base, trace

        aliases = [entity for entity in trace.entities if entity.matched_by == 'alias']
        if not trace.edges and not aliases:
            trace.fallback_reason = 'no_graph_contribution'
            return base, trace

        query = expand(question, trace.entities, trace.edges)
        try:
            expanded = select_evidence(vector.search(query, policy.candidates), policy)
        except (IndexUnavailable, QueryTooLong):
            expanded = []
        else:
            trace.expanded_queries.append(query)
        canonical = [entity.name for entity in trace.entities]
        expanded = [passage for passage in expanded
                    if any(term in passage.metadata['title'] for term in canonical)]

        tokenizer = vector.encoder.tokenizer
        graph_passages = []
        for edge in trace.edges[:4]:
            passage = edge.passage()
            tokens = len(tokenizer.encode(passage.text, add_special_tokens=True, verbose=False))
            graph_passages.append(replace(passage, metadata={**passage.metadata, 'tokens': tokens}))

        groups = (graph_passages, base, expanded) if '图谱' in question else (base[:1], graph_passages, base[1:], expanded)
        selected = merge_evidence(groups, policy)
        trace.evidence_ids = [passage.chunk_id for passage in selected]
        if trace.evidence_ids == trace.vector_evidence_ids:
            trace.fallback_reason = 'no_graph_contribution'
        else:
            trace.used_mode = 'hybrid'
            if aliases:
                trace.generation_question = canonicalize(question, aliases)
        return selected, trace
