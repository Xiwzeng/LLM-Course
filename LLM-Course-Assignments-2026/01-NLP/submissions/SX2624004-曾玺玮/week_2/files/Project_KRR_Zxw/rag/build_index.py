"""Create a persistent, versioned Chroma index from the prepared corpus."""

import argparse
from bisect import bisect_right
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import re

from chromadb import PersistentClient
from chromadb.config import Settings

from .corpus import WORK_DIR, config_path, read_jsonl, sha256 as file_sha256, write_json, write_jsonl
from .embedding import BgeEncoder, DEFAULT_THREADS, DIMENSION, MODEL_NAME, QUERY_PREFIX


MAX_TOKENS = 320
OVERLAP_TOKENS = 48
PARAGRAPHS = re.compile(r'\n\s*\n')
SENTENCES = re.compile(r'[。！？!?；;]+|\n')
MODEL_FILES = ('model.safetensors', 'config.json', 'tokenizer.json', 'tokenizer_config.json',
               'special_tokens_map.json', 'vocab.txt')


def passages(record, tokenizer):
    text = record['text']
    offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)['offset_mapping']
    if not offsets:
        raise ValueError(f"Document has no tokens: {record['doc_id']}")
    end_offsets = [stop for _, stop in offsets]
    paragraphs = [match.end() for match in PARAGRAPHS.finditer(text)]
    paragraph_ends = sorted({bisect_right(end_offsets, point) for point in paragraphs})
    sentence_ends = sorted({bisect_right(end_offsets, match.end()) for match in SENTENCES.finditer(text)})
    limit = MAX_TOKENS - tokenizer.num_special_tokens_to_add()
    start = 0
    chunk_index = 0
    while start < len(offsets):
        end = min(start + limit, len(offsets))
        if end < len(offsets):
            for boundaries in (paragraph_ends, sentence_ends):
                location = bisect_right(boundaries, end) - 1
                if location >= 0 and boundaries[location] >= start + int(limit * 0.72):
                    end = boundaries[location]
                    break

        char_start = offsets[start][0]
        while True:
            char_end = offsets[end - 1][1]
            content = text[char_start:char_end]
            token_count = len(tokenizer.encode(content, add_special_tokens=True))
            if token_count <= MAX_TOKENS:
                break
            end -= 1
        chunk_index += 1
        source = record['source']
        yield {
            'chunk_id': f"{record['doc_id']}:p{chunk_index:03d}",
            'text': content,
            'metadata': {
                'doc_id': record['doc_id'], 'title': record['title'], 'topic': record['topic'],
                'chunk_index': chunk_index, 'char_start': char_start, 'char_end': char_end,
                'paragraph_start': bisect_right(paragraphs, char_start) + 1,
                'paragraph_end': bisect_right(paragraphs, char_end - 1) + 1,
                'tokens': token_count, 'source_type': 'dataset',
                'dataset': source['dataset'], 'source_revision': source['revision'],
                'source_split': source['split'], 'source_file': source['file'],
                'source_line': source['line'], 'source_answer_index': source['answer_index'],
                'source_url': source['url'], 'source_license': source['license'],
            },
        }
        if end == len(offsets):
            break
        start = max(start + 1, end - OVERLAP_TOKENS)


def open_index(directory):
    return PersistentClient(path=str(directory), settings=Settings(anonymized_telemetry=False))


def write_index(directory, collection_name, identity, chunks, encoder, batch_size):
    client = open_index(directory)
    collection = client.get_or_create_collection(
        name=collection_name, configuration={'hnsw': {'space': 'cosine'}},
        metadata={'index_sha256': identity, 'embedding_model': MODEL_NAME, 'dimensions': DIMENSION},
        embedding_function=None,
    )
    if collection.metadata.get('index_sha256') != identity:
        raise ValueError('The existing Chroma collection differs from the prepared index.')
    expected = {chunk['chunk_id'] for chunk in chunks}
    existing = set(collection.get(include=[])['ids'])
    if existing - expected:
        raise ValueError('The existing collection contains IDs outside this index build.')
    pending = sorted((chunk for chunk in chunks if chunk['chunk_id'] not in existing),
                     key=lambda chunk: chunk['metadata']['tokens'])
    for offset in range(0, len(pending), batch_size):
        batch = pending[offset:offset + batch_size]
        documents = [chunk['text'] for chunk in batch]
        collection.upsert(ids=[chunk['chunk_id'] for chunk in batch], documents=documents,
                          metadatas=[chunk['metadata'] for chunk in batch], embeddings=encoder.encode(documents))
        completed = min(offset + batch_size, len(pending))
        if offset == 0 or offset // batch_size % 20 == 0 or completed == len(pending):
            print(f'Indexed {len(existing) + completed}/{len(chunks)} chunks', flush=True)
    if collection.count() != len(expected) or set(collection.get(include=[])['ids']) != expected:
        raise ValueError('Chroma does not contain the expected chunk IDs after writing.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir', type=Path, default=WORK_DIR)
    parser.add_argument('--index-dir', type=Path, default=config_path('KRR_CHROMA_PATH', '.runtime/chroma'))
    parser.add_argument('--model-dir', type=Path,
                        default=config_path('KRR_EMBEDDING_DIR', '.runtime/embedding/bge-small-zh-v1.5'))
    parser.add_argument('--threads', type=int, default=DEFAULT_THREADS)
    parser.add_argument('--batch-size', type=int, default=32)
    args = parser.parse_args()
    if args.threads < 1 or args.batch_size < 1:
        parser.error('--threads and --batch-size must be positive.')
    corpus_path = args.work_dir / 'corpus.jsonl'
    corpus_manifest_path = args.work_dir / 'corpus_manifest.json'
    corpus_manifest = json.loads(corpus_manifest_path.read_text(encoding='utf-8'))
    corpus_hash = file_sha256(corpus_path)
    if corpus_hash != corpus_manifest['corpus_sha256']:
        raise ValueError('The prepared corpus does not match its manifest.')

    encoder = BgeEncoder(args.model_dir, args.threads)
    records = list(read_jsonl(corpus_path))
    chunks = [chunk for record in records for chunk in passages(record, encoder.tokenizer)]
    if len({chunk['chunk_id'] for chunk in chunks}) != len(chunks):
        raise ValueError('The chunk IDs are not unique.')
    chunks_path = args.work_dir / 'chunks.jsonl'
    write_jsonl(chunks_path, chunks)
    configuration = {
        'corpus_sha256': corpus_hash, 'chunks_sha256': file_sha256(chunks_path),
        'embedding': {'model': MODEL_NAME, 'dimension': DIMENSION, 'pooling': 'cls',
                      'normalized': True, 'query_prefix': QUERY_PREFIX, 'runtime': 'pytorch-cpu',
                      'files_sha256': {name: file_sha256(args.model_dir / name) for name in MODEL_FILES}},
        'chunking': {'max_tokens': MAX_TOKENS, 'overlap_tokens': OVERLAP_TOKENS,
                     'boundary': 'paragraph, then sentence, then tokenizer offset'},
        'distance': 'cosine',
        'versions': {name: version(name) for name in ('chromadb', 'transformers', 'torch')},
    }
    identity = sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()
    collection_name = f'medical-{identity[:16]}'
    write_index(args.index_dir, collection_name, identity, chunks, encoder, args.batch_size)
    write_json(args.work_dir / 'index_manifest.json', {
        **configuration, 'index_sha256': identity, 'collection': collection_name,
        'original_records': len(records), 'indexed_chunks': len(chunks),
        'maximum_chunk_tokens': max(chunk['metadata']['tokens'] for chunk in chunks),
    })
    print(f'Prepared {collection_name} at {args.index_dir}', flush=True)


if __name__ == '__main__':
    main()
