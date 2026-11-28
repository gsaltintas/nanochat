"""
One tokenizer per language, no shared/union vocabulary.

Every language has its own byte-level BPE (`<dir>/<lang>/tokenizer.json`, trained by
src/tokenization/train_mono_bpe.py). Token ids are language-local: id i can mean different strings in
different languages, and all languages index the same embedding / lm_head rows. The model has to infer the
language from context. The special-token block is identical in every tokenizer (same BOS id).

A document is routed to its own language's tokenizer (the source of each document is known), optionally only
with probability `mono_p` (otherwise the shared tokenizer is used; see mixture_loader).
"""
import os

from nanochat.hf_tokenizer import HFTokenizer


class MonoTokenizers:
    def __init__(self, root, langs, bos_token="<|bos|>"):
        self.root = root
        self.toks = {l: HFTokenizer(os.path.join(root, l), bos_token=bos_token) for l in langs}
        bos = {t.get_bos_token_id() for t in self.toks.values()}
        assert len(bos) == 1, f"per-language tokenizers disagree on the BOS id: {bos}"
        self.bos_token_id = bos.pop()
        self._tb = {}

    def __getitem__(self, lang):
        return self.toks[lang]

    def get_bos_token_id(self):
        return self.bos_token_id

    def get_vocab_size(self):
        """Rows needed in the embedding table: the largest per-language vocabulary."""
        return max(t.get_vocab_size() for t in self.toks.values())

    def token_bytes(self, lang, vocab_size, device="cpu"):
        """UTF-8 byte length per id of `lang`'s tokenizer, zero-padded to `vocab_size` rows (for bpb)."""
        key = (lang, vocab_size, str(device))
        if key not in self._tb:
            import torch
            tb = torch.zeros(vocab_size, dtype=torch.int32)
            lst = self.toks[lang].token_bytes_list()
            tb[: len(lst)] = torch.tensor(lst, dtype=torch.int32)
            self._tb[key] = tb.to(device)
        return self._tb[key]
