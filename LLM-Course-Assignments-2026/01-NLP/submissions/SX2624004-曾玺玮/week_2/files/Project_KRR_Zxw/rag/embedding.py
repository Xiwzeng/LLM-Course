"""Local BGE encodings for indexing and query verification."""

import os

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


MODEL_NAME = 'BAAI/bge-small-zh-v1.5'
DIMENSION = 512
QUERY_PREFIX = '为这个句子生成表示以用于检索相关文章：'
DEFAULT_THREADS = min(12, os.cpu_count() or 1)


class BgeEncoder:
    def __init__(self, model_dir, threads=DEFAULT_THREADS):
        torch.set_num_threads(threads)
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, use_fast=True)
        self.model = AutoModel.from_pretrained(model_dir, local_files_only=True, use_safetensors=True).eval()
        if self.model.config.hidden_size != DIMENSION or not self.tokenizer.is_fast:
            raise ValueError('Expected the 512-dimensional BGE model and a fast tokenizer.')

    def encode(self, texts, *, query=False):
        if query:
            texts = [QUERY_PREFIX + text for text in texts]
        batch = self.tokenizer(texts, padding=True, truncation=False, return_tensors='pt', verbose=False)
        if batch.input_ids.shape[1] > self.model.config.max_position_embeddings:
            raise ValueError('Embedding input exceeds the verified model context.')
        with torch.inference_mode():
            hidden = self.model(**batch).last_hidden_state[:, 0]
            vectors = torch.nn.functional.normalize(hidden, dim=1).numpy()
        if vectors.shape != (len(texts), DIMENSION) or not np.isfinite(vectors).all():
            raise ValueError('Unexpected BGE vector shape or non-finite values.')
        return vectors
