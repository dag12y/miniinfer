import itertools

from tokenizers import Tokenizer, decoders, models
from transformers import PreTrainedTokenizerFast

from miniinfer.replicas import _bytelevel_token_decoder, _Decoding


def test_bytelevel_events_match_full_history():
    # ByteLevel maps raw bytes F0 9F 98 80 to these four vocabulary characters.
    vocab = ["a", "Ġx", "ð", "Ł", "ĺ", "Ģ", "að", "<end>", "<skip>"]
    backend = Tokenizer(models.BPE(dict(zip(vocab, range(len(vocab)), strict=True)), []))
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<end>",
                                        additional_special_tokens=["<skip>"])
    decode_one = _bytelevel_token_decoder(tokenizer)
    assert decode_one is not None

    def compare(ids, reason):
        ref, candidate = _Decoding(), _Decoding(decode_one=decode_one)
        for i, token in enumerate(ids):
            args = tokenizer, token, reason if i == len(ids) - 1 else None, (7,)
            assert candidate.event(*args) == ref.event(*args)
        assert candidate.token_ids == ref.token_ids

    for tokens in itertools.product(range(7), repeat=3):
        compare(tokens, "length")
    compare([6, 3, 8, 4, 5, 1, 7], "stop")
    compare([2, 3, None], "length")
    backend.decoder = decoders.WordPiece()
    assert _bytelevel_token_decoder(PreTrainedTokenizerFast(tokenizer_object=backend)) is None
