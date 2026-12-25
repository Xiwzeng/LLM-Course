"""Load the project's NER weights once and decode character-level BIO spans."""

from dataclasses import dataclass
from functools import cached_property
import pickle
from types import SimpleNamespace

from safetensors.torch import load_model
import torch
from transformers import BertConfig, BertTokenizer

from .corpus import PROJECT_DIR


MODEL_DIR = PROJECT_DIR / 'system' / 'ner' / 'output' / 'model'
MAX_NER_CHARS = 126  # The saved model uses a 128-token input including CLS and SEP.
ENTITY_TYPES = {'diseases', 'drugs', 'symptoms'}


class NerUnavailable(RuntimeError):
    pass


class LabelReader(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError('The label file may only contain simple values.')


@dataclass(frozen=True)
class Mention:
    text: str
    kind: str
    begin: int
    end: int


def decode_spans(question, tags):
    if len(question) != len(tags):
        raise ValueError('The NER labels and character offsets differ.')
    mentions = []
    start, current = 0, None
    for index, tag in enumerate([*tags, 'O']):
        prefix, _, kind = tag.partition('-')
        if prefix == 'I' and kind == current:
            continue
        if current is not None:
            mentions.append(Mention(question[start:index], current, start, index))
        current = kind if prefix in {'B', 'I'} and kind in ENTITY_TYPES else None
        start = index
    return mentions


class EntityRecognizer:
    def __init__(self, directory=MODEL_DIR):
        self.directory = directory

    @cached_property
    def resources(self):
        from system.ner.source.models import Roberta_Bilstm_CRF

        tokenizer = BertTokenizer.from_pretrained(self.directory, do_lower_case=True, local_files_only=True)
        with (self.directory / 'label2id.pkl').open('rb') as file:
            label_map = LabelReader(file).load()
        expected = {'O'} | {f'{prefix}-{kind}' for kind in ENTITY_TYPES for prefix in ('B', 'I')}
        if not isinstance(label_map, dict) or label_map.keys() != expected or set(label_map.values()) != set(range(7)):
            raise ValueError('Unexpected label map for the existing NER checkpoint.')
        config = BertConfig.from_pretrained(self.directory, num_labels=len(label_map), local_files_only=True)
        model = Roberta_Bilstm_CRF(config, SimpleNamespace(need_crf=True), need_birnn=True, rnn_dim=128)
        load_model(model, str(self.directory / 'model.safetensors'), strict=True)
        return model.eval(), tokenizer, {value: label for label, value in label_map.items()}

    def extract(self, question):
        if not question or len(question) > MAX_NER_CHARS:
            return []
        try:
            model, tokenizer, labels = self.resources
            tokens = tokenizer.convert_tokens_to_ids([char.lower() for char in question])
            ids = tokenizer.build_inputs_with_special_tokens(tokens)
            mask = torch.tensor([[True] * len(ids) + [False] * (128 - len(ids))])
            input_ids = torch.tensor([ids + [tokenizer.pad_token_id] * (128 - len(ids))])
            with torch.inference_mode():
                prediction = model.predict(input_ids, torch.zeros_like(input_ids), mask)[0]
            return decode_spans(question, [labels[tag] for tag in prediction[1:-1]])
        except (ImportError, OSError, RuntimeError, ValueError, pickle.PickleError) as exc:
            raise NerUnavailable('The existing NER model could not be used.') from exc
