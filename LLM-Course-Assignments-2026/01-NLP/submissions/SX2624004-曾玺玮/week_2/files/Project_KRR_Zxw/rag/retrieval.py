"""Read and search the frozen Chroma medical corpus."""

from dataclasses import dataclass
from functools import cached_property
import json
from math import isfinite
from pathlib import Path

from chromadb.errors import ChromaError

from .build_index import MODEL_FILES, open_index
from .corpus import WORK_DIR, config_path, normalize, sha256
from .embedding import BgeEncoder, DIMENSION, MODEL_NAME, QUERY_PREFIX


class IndexUnavailable(RuntimeError):
    """The vector index or its embedding model cannot be used."""


class QueryTooLong(ValueError):
    """The question exceeds the embedding context."""


@dataclass(frozen=True)
class Passage:
    chunk_id: str
    text: str
    metadata: dict
    distance: float | None = None


@dataclass(frozen=True)
class RetrievalPolicy:
    candidates: int = 10
    max_passages: int = 5
    evidence_tokens: int = 1280
    max_distance: float = 0.40
    max_distance_gap: float = 0.025


def select_evidence(passages, policy):
    distances = [item.distance for item in passages if item.distance is not None and isfinite(item.distance)]
    if not distances:
        return []
    cutoff = min(policy.max_distance, min(distances) + policy.max_distance_gap)
    selected = []
    ids, texts = set(), set()
    tokens = 0
    for passage in passages:
        distance = passage.distance
        if distance is None or not isfinite(distance) or distance > cutoff:
            continue
        key = normalize(passage.text)
        if not key or key in texts or passage.chunk_id in ids:
            continue
        meta = passage.metadata
        if any(old.metadata['doc_id'] == meta['doc_id']
               and old.metadata['char_start'] <= meta['char_start']
               and old.metadata['char_end'] >= meta['char_end'] for old in selected):
            continue
        if tokens + meta['tokens'] > policy.evidence_tokens:
            continue
        selected.append(passage)
        ids.add(passage.chunk_id)
        texts.add(key)
        tokens += meta['tokens']
        if len(selected) == policy.max_passages:
            break
    return selected


def read_passages(ids, documents, metadata, distances):
    passages = []
    for chunk_id, text, meta, distance in zip(ids, documents, metadata, distances, strict=True):
        if not isinstance(text, str) or not isinstance(meta, dict) or not all(
            key in meta for key in ('doc_id', 'title', 'tokens', 'char_start', 'char_end', 'paragraph_start',
                                    'paragraph_end', 'source_url', 'source_revision', 'source_split',
                                    'source_file', 'source_line', 'source_answer_index', 'source_license')
        ):
            raise ValueError('A stored passage is missing text or provenance.')
        passages.append(Passage(chunk_id, text, meta, distance))
    return passages


class VectorRetriever:
    def __init__(self, index_dir=None, manifest_path=None, model_dir=None):
        self.index_dir = Path(index_dir or config_path('KRR_CHROMA_PATH', '.runtime/chroma'))
        self.manifest_path = Path(manifest_path or WORK_DIR / 'index_manifest.json')
        self.model_dir = Path(model_dir or config_path('KRR_EMBEDDING_DIR', '.runtime/embedding/bge-small-zh-v1.5'))

    @cached_property
    def manifest(self):
        manifest = json.loads(self.manifest_path.read_text(encoding='utf-8'))
        if manifest['distance'] != 'cosine' or manifest['embedding']['model'] != MODEL_NAME:
            raise ValueError('The index uses an incompatible distance or embedding model.')
        if manifest['embedding']['dimension'] != DIMENSION or manifest['embedding']['query_prefix'] != QUERY_PREFIX:
            raise ValueError('The index uses an incompatible dimension or query instruction.')
        return manifest

    @cached_property
    def collection(self):
        if not (self.index_dir / 'chroma.sqlite3').is_file():
            raise FileNotFoundError('The persisted vector index is missing.')
        manifest = self.manifest
        collection = open_index(self.index_dir).get_collection(manifest['collection'], embedding_function=None)
        if collection.metadata['index_sha256'] != manifest['index_sha256']:
            raise ValueError('Chroma collection identity does not match the manifest.')
        if collection.count() != manifest['indexed_chunks']:
            raise ValueError('The persisted Chroma collection is incomplete.')
        return collection

    @cached_property
    def encoder(self):
        if {name: sha256(self.model_dir / name) for name in MODEL_FILES} != self.manifest['embedding']['files_sha256']:
            raise ValueError('The local BGE files do not match the index manifest.')
        return BgeEncoder(self.model_dir)

    def search(self, question, candidates):
        try:
            collection = self.collection
            encoder = self.encoder
            tokens = encoder.tokenizer.encode(QUERY_PREFIX + question, add_special_tokens=True, verbose=False)
            if len(tokens) > encoder.model.config.max_position_embeddings:
                raise QueryTooLong('Question exceeds the BGE input context.')
            embeddings = encoder.encode([question], query=True)
            result = collection.query(query_embeddings=embeddings, n_results=candidates,
                                      include=['documents', 'metadatas', 'distances'])
            return read_passages(result['ids'][0], result['documents'][0],
                                 result['metadatas'][0], result['distances'][0])
        except QueryTooLong:
            raise
        except (ChromaError, OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError, ImportError) as exc:
            raise IndexUnavailable('The vector retrieval backend is unavailable.') from exc

    def get(self, chunk_id):
        try:
            result = self.collection.get(ids=[chunk_id], include=['documents', 'metadatas'])
            if not result['ids']:
                return None
            return read_passages(result['ids'], result['documents'], result['metadatas'], [None])[0]
        except (ChromaError, OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise IndexUnavailable('The source index is unavailable.') from exc
