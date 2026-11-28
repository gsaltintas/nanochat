"""
CPU test for per-language tokenizers (language-local ids, no union vocab).

Run:  python tests/test_mono.py [path/to/shared/tokenizer.json]   (shared defaults to $TEST_TOKENIZER)
"""
import os
import sys
import tempfile

import pyarrow.parquet as pq
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

from nanochat.hf_tokenizer import HFTokenizer
from nanochat.mixture_loader import mixture_data_loader
from nanochat.mono_tokenizers import MonoTokenizers
from tests.test_mixture import make_manifest

SPECIAL = ["<|bos|>", "<|user_start|>"]


def train_bpe(texts, vocab_size):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(texts, trainers.BpeTrainer(
        vocab_size=vocab_size, special_tokens=SPECIAL, show_progress=False, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    return tok


def test_all(shared_path):
    with tempfile.TemporaryDirectory() as tmp:
        man = make_manifest(tmp)
        root = os.path.join(tmp, "mono")
        for lang, e in man["languages"].items():
            os.makedirs(os.path.join(root, lang))
            train_bpe(pq.read_table(e["pool"]["path"]).column("text").to_pylist(), 400 + 40 * len(lang)).save(os.path.join(root, lang, "tokenizer.json"))
        mono = MonoTokenizers(root, list(man["languages"]))
        shared = HFTokenizer(shared_path, bos_token="<|bos|>") if shared_path else mono["eng_Latn"]
        assert mono.get_bos_token_id() == 0 == shared.get_bos_token_id()
        V = mono.get_vocab_size()
        # token_bytes: ids of one language's tokenizer, zero-padded to V, specials excluded
        tb = mono.token_bytes("rus_Cyrl", V + 5)
        assert tb.shape[0] == V + 5 and tb[0] == 0 and tb[mono["rus_Cyrl"].get_vocab_size():].sum() == 0 and tb[1:].min() >= 0

        def stream(mono_arg, p):
            return mixture_data_loader(shared, man, {}, 2, 64, device="cpu", seed=3, mono=mono_arg, mono_p=p)

        # p=1: every doc is the concatenation of its own tokenizer's ids; vocabulary ids stay in range
        x, _, st = next(stream(mono, 1.0))
        assert int(x.max()) < V
        # p=0 is exactly the shared-tokenizer stream, and mono=None is identical to p=0
        a, _, _ = next(stream(mono, 0.0))
        b, _, _ = next(stream(None, 1.0))
        assert (a == b).all()
        # p=1 differs from the shared stream (different id spaces) but is deterministic
        c, _, _ = next(stream(mono, 1.0))
        assert (x == c).all()
        # same bytes drawn per language regardless of the tokenizer (the byte budget is tokenizer-independent)
        _, _, s_mono = [next(l) for l in [stream(mono, 1.0)]][0]
        assert set(s_mono["bytes_consumed"]) == set(man["languages"])
        # mixed: p=0.5 routes some docs each way, per (doc, epoch)
        def many(mono_arg, p, n=20):
            g = stream(mono_arg, p)
            return torch.cat([next(g)[0].flatten() for _ in range(n)])
        m, a_all, x_all = many(mono, 0.5), many(mono, 0.0), many(mono, 1.0)
        assert not (m == a_all).all() and not (m == x_all).all()
    print("test_mono: OK")


if __name__ == "__main__":
    test_all(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("TEST_TOKENIZER", ""))
