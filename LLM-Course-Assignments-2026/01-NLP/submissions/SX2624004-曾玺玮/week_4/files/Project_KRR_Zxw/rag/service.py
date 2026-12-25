"""Coordinate retrieval, grounding checks and RAG response construction."""

import re
from urllib.parse import quote

from pydantic import BaseModel, Field

from .generation import ContextUsage, InvalidModelOutput, Reason, Status
from .graph_retrieval import GRAPH_PREFIX, GraphUnavailable
from .hybrid_retrieval import RetrievalTrace, vector_trace
from .retrieval import IndexUnavailable, Passage, RetrievalPolicy, select_evidence


UNBOUND_REFERENCE = re.compile(
    r'^(?:请问[，,:\s]*)?(?:(?:刚才|前面|之前|上面)(?:说的|提到的)?[那这](?:个|项|种|些)|'
    r'(?:它|这个|那个|这项|那项|这种|那种|该(?:病|检查|项目|指标))'
    r'(?:具体|主要|一般|通常|还)?(?:是(?:什么|怎么|不是)|有(?:什么|哪些|没有)|怎么|能不能|能否|'
    r'需要|要不要|测什|查什|该怎么))'
)
REFERENCE_CUE = re.compile(r'刚才|前面|上面|之前|它|[这那][个项种些]|该(?:病|检查|项目|指标)')
UNSPECIFIED_REQUEST = re.compile(r'^(?:请问[，,：:\s]*)?(?:该|要)?(?:怎么|如何)(?:检查|就诊|治疗)[？?。]*$')
FOLLOWUP = re.compile(r'^(?:那(?:么|呢|[,，]|[个项种些])|这[个项种些]|还有|另外呢|然后|同样|刚才|之前|前面|上面|它|该(?:病|检查|项目|指标)|'
                      r'(?:一般|通常|主要|常见)?(?:有哪些|有什么|会有什么|表现为))')
BILINGUAL_NAME = re.compile(
    r'([A-Za-z][A-Za-z0-9-]{1,16})[（(]([\u4e00-\u9fff]{2,16})[）)]|'
    r'([\u4e00-\u9fff]{2,16})[（(]([A-Za-z][A-Za-z0-9-]{1,16})[）)]'
)
CLAIM_MARKUP = re.compile(r'https?://|www\.|\[|\]|<|>', re.IGNORECASE)
SENTENCE_BREAK = re.compile(r'[。！？!?；;\n]')


class Citation(BaseModel):
    number: int
    chunk_id: str
    doc_id: str
    title: str
    excerpts: list[str]
    source_url: str
    source_path: str
    source_line: int
    source_answer_index: int
    source_type: str = 'dataset'


class SourceRecord(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    text: str
    source_url: str
    source_revision: str
    source_split: str
    source_file: str
    source_line: int
    source_answer_index: int
    source_license: str
    char_start: int
    char_end: int
    paragraph_start: int
    paragraph_end: int
    source_type: str = 'dataset'


class ChatResponse(BaseModel):
    answer: str
    status: Status
    reason: Reason
    citations: list[Citation] = Field(default_factory=list)
    session_id: str | None = None
    retrieval_question: str | None = None
    document_title: str | None = None
    context: ContextUsage | None = None
    retrieval: RetrievalTrace | None = None


def source_record(passage: Passage):
    fields = SourceRecord.model_fields.keys() - {'chunk_id', 'text', 'source_type'}
    return SourceRecord(chunk_id=passage.chunk_id, text=passage.text,
                        source_type=passage.metadata.get('source_type', 'dataset'),
                        **{key: passage.metadata[key] for key in fields})


def checked_quote(evidence, reference):
    passage = evidence.get(reference.id)
    parts = reference.quote.split()
    size = len(''.join(parts))
    if passage is None or size < 2 or not any(char.isalnum() for char in reference.quote):
        raise InvalidModelOutput('Unknown evidence ID or unusable quotation.')
    pattern = r'\s+'.join(map(re.escape, parts))
    match = re.search(pattern, passage.text)
    if not match:
        raise InvalidModelOutput('The quotation is absent from the selected passage.')
    if size >= 6:
        return passage, match.group()
    if re.search(pattern, passage.text[match.end():]):
        raise InvalidModelOutput('The short quotation occurs more than once.')
    start, end = max(0, match.start() - 64), min(len(passage.text), match.end() + 64)
    for boundary in SENTENCE_BREAK.finditer(passage.text, start, match.start()):
        start = boundary.end()
    boundary = SENTENCE_BREAK.search(passage.text, match.end(), end)
    end = boundary.end() if boundary else end
    return passage, passage.text[start:end].strip()


def clarification():
    return ChatResponse(
        status='needs_clarification', reason='ambiguous_question',
        answer='请补充要查询的疾病、症状或检查名称，或说明问题中的代词具体指什么。',
    )


def insufficient():
    return ChatResponse(
        status='insufficient_evidence', reason='missing_evidence',
        answer='当前知识库缺少能直接支持这个回答的证据，暂时无法确定。',
    )


def expand_known_aliases(question, topic):
    for match in BILINGUAL_NAME.finditer(topic):
        alias, name = (match[1], match[2]) if match[1] else (match[4], match[3])
        if name not in question:
            pattern = r'(?<![A-Za-z0-9])' + re.escape(alias) + r'(?![A-Za-z0-9])'
            question = re.sub(pattern, lambda _: f'{name}（{alias}）', question, flags=re.IGNORECASE)
    return question


def render_reply(reply, evidence):
    used = {}

    def cite(reference):
        passage, excerpt = checked_quote(evidence, reference)
        if passage.chunk_id not in used:
            meta = passage.metadata
            path = f"/api/sources/{quote(passage.chunk_id, safe=':')}"
            if session_id := meta.get('session_id'):
                path += f'?session_id={quote(session_id, safe="")}'
            used[passage.chunk_id] = Citation(
                number=len(used) + 1, chunk_id=passage.chunk_id, doc_id=meta['doc_id'], title=meta['title'],
                excerpts=[], source_url=meta['source_url'], source_line=meta['source_line'],
                source_answer_index=meta['source_answer_index'],
                source_type=meta.get('source_type', 'dataset'),
                source_path=path,
            )
        citation = used[passage.chunk_id]
        if excerpt not in citation.excerpts:
            citation.excerpts.append(excerpt)
        return citation.number

    if reply.status == 'answered' and reply.reason == 'supported' and reply.claims and not reply.conflict:
        lines = []
        for claim in reply.claims:
            if CLAIM_MARKUP.search(claim.text):
                raise InvalidModelOutput('The claim includes a model-supplied link or label.')
            numbers = dict.fromkeys(cite(ref) for ref in claim.evidence)
            markers = ''.join(f'[{number}]' for number in numbers)
            lines.append(f'{claim.text}{markers}')
        return ChatResponse(answer='\n'.join(lines), status=reply.status, reason=reply.reason,
                            citations=list(used.values()))
    if reply.status == 'insufficient_evidence' and reply.reason == 'conflicting_evidence':
        for reference in reply.conflict:
            cite(reference)
        if len(used) >= 2 and len({excerpt for item in used.values() for excerpt in item.excerpts}) >= 2:
            markers = ''.join(f'[{item.number}]' for item in used.values())
            return ChatResponse(answer=f'检索到的资料给出了冲突信息，当前证据无法确定结论。{markers}',
                                status=reply.status, reason=reply.reason, citations=list(used.values()))
    if reply.claims:
        raise InvalidModelOutput('A non-answer must not include factual claims.')
    if reply.status == 'needs_clarification' and reply.reason == 'ambiguous_question' and not reply.conflict:
        return clarification()
    if reply.status == 'insufficient_evidence' and reply.reason == 'missing_evidence' and not reply.conflict:
        return insufficient()
    raise InvalidModelOutput('The decision and its supporting evidence do not agree.')


class RagService:
    def __init__(self, retriever, generator, policy=RetrievalPolicy(), hybrid=None):
        self.retriever = retriever
        self.generator = generator
        self.policy = policy
        self.hybrid = hybrid

    def retrieve(self, question, mode='vector'):
        matches = self.retriever.search(question, self.policy.candidates)
        base = select_evidence(matches, self.policy)
        if mode == 'hybrid' and self.hybrid is not None:
            return self.hybrid.select(question, self.retriever, self.policy, base)
        trace = vector_trace(mode, base)
        if mode == 'hybrid':
            trace.fallback_reason = 'graph_unavailable'
        return base, trace

    def chat(self, question, mode='vector'):
        if UNBOUND_REFERENCE.search(question) or UNSPECIFIED_REQUEST.fullmatch(question):
            return clarification()
        selected, trace = self.retrieve(question, mode)
        result = self._answer(trace.generation_question or question, selected) if selected else insufficient()
        return result.model_copy(update={'retrieval': trace})

    def _answer(self, question, selected, document=None, history=()):
        evidence = {f'E{index}': item for index, item in enumerate(selected, 1)}
        usage = None
        for repair in (False, True):
            try:
                if document:
                    reply, usage = self.generator.generate_document(question, evidence, list(history), repair=repair)
                else:
                    reply = self.generator.generate(question, evidence, repair=repair)
                response = render_reply(reply, evidence)
                if response.status == 'needs_clarification' and not REFERENCE_CUE.search(question):
                    response = insufficient()
                return response.model_copy(update={'context': usage})
            except InvalidModelOutput:
                continue
        return insufficient().model_copy(update={'context': usage})

    def chat_session(self, session, question, document=None, use_document=True, mode='vector'):
        with session.lock:
            if document is not None:
                session.check_document_capacity(document)
            active = document if document is not None else (
                session.documents[-1] if use_document and session.documents else None
            )
            history = [item['question'] for item in session.history]
            resolved = question
            followup = FOLLOWUP.search(question) or UNSPECIFIED_REQUEST.fullmatch(question)
            if followup and session.topic and document is None:
                try:
                    rewrite = self.generator.rewrite(question, history, session.topic)
                    resolved = '' if rewrite.ambiguous else expand_known_aliases(rewrite.question, session.topic)
                except InvalidModelOutput:
                    resolved = ''
            elif followup and not active:
                resolved = ''
            if not resolved:
                response = clarification()
            elif active:
                response = self._answer(resolved, active.passages.values(), document=active, history=history)
            else:
                response = self.chat(resolved, mode=mode)

            if document is not None and resolved:
                session.documents.append(document)
            if resolved and response.status != 'needs_clarification':
                session.topic = resolved
            session.history.append({'question': question, 'answer': response.answer, 'status': response.status})
            return response.model_copy(update={
                'session_id': session.id, 'retrieval_question': resolved or None,
                'document_title': active.title if active and (document is None or resolved) else None,
            })

    def get_source(self, chunk_id):
        if chunk_id.startswith(GRAPH_PREFIX):
            try:
                passage = self.hybrid.graph.get(chunk_id) if self.hybrid else None
            except GraphUnavailable as exc:
                raise IndexUnavailable('The graph evidence source is unavailable.') from exc
        else:
            passage = self.retriever.get(chunk_id)
        return source_record(passage) if passage is not None else None
