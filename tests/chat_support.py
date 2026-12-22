"""Checkpoint-free chat templates for the model adapters."""

from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import TokenizersBackend

TURNS = [
    {"role": "user", "content": "a"},
    {"role": "assistant", "content": "b"},
    {"role": "user", "content": "c"},
]


def byte_tokenizer(
    template: str = "{% for m in messages %}{{ m.content }}{% endfor %}", *markers: str
) -> TokenizersBackend:
    """One token per byte except for the model's control markers."""
    byte = pre_tokenizers.ByteLevel(add_prefix_space=False)
    alphabet = {c: i for i, c in enumerate(sorted(byte.alphabet()))}
    bpe = Tokenizer(models.BPE(alphabet, []))
    bpe.pre_tokenizer, bpe.decoder = byte, decoders.ByteLevel()
    bpe.add_special_tokens(list(markers))
    return TokenizersBackend(tokenizer_object=bpe, chat_template=template)
