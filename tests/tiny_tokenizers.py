"""Three kinds of tokenizer, trained in the test on invented text."""

from tokenizers import Tokenizer, decoders, normalizers, pre_tokenizers, processors
from tokenizers.models import BPE, Unigram, WordPiece
from tokenizers.trainers import BpeTrainer, UnigramTrainer, WordPieceTrainer

TEXTS = [
    "Ann Lee lives in Oslo, at 12 Hill Street.",
    "Bo Nilsen moved from Bergen to Oslo in 2019.",
    "Who is named in the text? Call Ann on 555 0142.",
]
KINDS = ("wordpiece", "byte_level_bpe", "unigram")


def tiny_tokenizer(kind: str) -> Tokenizer:
    """Return a tokenizer as BERT, RoBERTa or XLM-RoBERTa has it, with few tokens."""
    if kind == "wordpiece":
        tokenizer = Tokenizer(WordPiece(unk_token="[UNK]"))
        tokenizer.normalizer = normalizers.BertNormalizer(lowercase=False)
        tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
        special = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"]
        trainer = WordPieceTrainer(vocab_size=90, special_tokens=special)
        tokenizer.train_from_iterator(TEXTS, trainer)
        tokenizer.post_processor = processors.BertProcessing(("[SEP]", 3), ("[CLS]", 2))
        return tokenizer
    special = ["<pad>", "<unk>", "<s>", "</s>"]
    if kind == "byte_level_bpe":
        tokenizer = Tokenizer(BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        trainer = BpeTrainer(
            vocab_size=300,
            special_tokens=special,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
    else:
        tokenizer = Tokenizer(Unigram())
        tokenizer.normalizer = normalizers.NFKC()
        tokenizer.pre_tokenizer = pre_tokenizers.Metaspace()
        trainer = UnigramTrainer(vocab_size=60, special_tokens=special, unk_token="<unk>")
    tokenizer.train_from_iterator(TEXTS, trainer)
    tokenizer.post_processor = processors.RobertaProcessing(
        ("</s>", 3),
        ("<s>", 2),
        trim_offsets=kind == "byte_level_bpe",
        add_prefix_space=False,
    )
    return tokenizer
