"""A tiny encoder with its tokenizer, and invented records it can learn."""

from pathlib import Path

import torch
from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

from tests.tiny_tokenizers import tiny_tokenizer
from token_classification.records import Record, Span

CLASSES = ["PERSON", "PLACE"]


def save_tiny_encoder(folder: Path) -> Path:
    """Write a checkpoint of random weights, as a download from a hub would be."""
    tokenizer = tiny_tokenizer("wordpiece")
    torch.manual_seed(0)
    config = BertConfig(
        vocab_size=tokenizer.get_vocab_size(),
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    BertModel(config).save_pretrained(folder)
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="[PAD]", model_max_length=64
    ).save_pretrained(folder)
    return folder


def invented_records(question: str | None = None) -> list[Record]:
    """Return twenty labelled records, some longer than one window of 24 tokens."""
    people, places = ("Ann", "Bo", "Lee", "Nilsen"), ("Oslo", "Bergen", "Hill", "Street")
    records = []
    for number in range(20):
        text, spans = "", []
        for part in range(1 + number % 4):
            who, where = people[(number + part) % 4], places[(number // 4 + part) % 4]
            text += who
            spans.append(Span(len(text) - len(who), len(text), "PERSON"))
            text += f" lives in {where}"
            spans.append(Span(len(text) - len(where), len(text), "PLACE"))
            text += ". "
        records.append(Record(f"r-{number}", text, question, tuple(spans)))
    return records
