"""
Growable byte-level vocabulary for vocabulary-curriculum learning (Yu, 2025, arXiv:2502.17910).

The vocabulary starts as the 256 raw bytes (+ one BOS id) and only ever grows: every added token is the
concatenation of tokens that were already in the vocabulary. Ids are append-only, so row i of the embedding /
lm_head matrices is token i for the whole curriculum (the paper's invariants 2 and 3).

Encoding follows the paper: *unrestricted* greedy longest match (no pre-tokenization, merges may cross spaces and
punctuation). At each position the longest vocabulary entry that matches the following bytes is taken.
The hot loop is a tiny C routine (hash set of token byte strings, compiled on first use and cached next to the
vocab); if no C compiler is available a pure-Python fallback with identical output is used.

Same interface as HFTokenizer for the parts the training code uses.
"""
import ctypes
import hashlib
import json
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

VOCAB_FILE = "curriculum_vocab.json"
N_BYTES = 256
BOS_ID = 256

_C_SRC = r"""
#include <stdint.h>
#include <string.h>
static inline uint64_t fnv_step(uint64_t h, uint8_t b) { return (h ^ b) * 1099511628211ULL; }
#define FNV0 1469598103934665603ULL

void build_table(const uint8_t *blob, const int64_t *off, const int32_t *len, int32_t n, int32_t *table, int64_t mask) {
    for (int64_t i = 0; i <= mask; i++) table[i] = -1;
    for (int32_t id = 0; id < n; id++) {
        if (len[id] == 0) continue;               /* BOS / empty */
        uint64_t h = FNV0;
        for (int32_t k = 0; k < len[id]; k++) h = fnv_step(h, blob[off[id] + k]);
        int64_t s = (int64_t)(h & (uint64_t)mask);
        while (table[s] != -1) s = (s + 1) & mask;
        table[s] = id;
    }
}

/* greedy longest match; returns number of tokens written (out must hold n entries) */
int64_t encode(const uint8_t *data, int64_t n, const uint8_t *blob, const int64_t *off, const int32_t *len,
               const int32_t *table, int64_t mask, int32_t maxlen, int32_t *out) {
    uint64_t hs[4096];
    int64_t i = 0, m = 0;
    while (i < n) {
        int32_t lim = (int32_t)((n - i) < maxlen ? (n - i) : maxlen);
        uint64_t h = FNV0;
        for (int32_t L = 1; L <= lim; L++) { h = fnv_step(h, data[i + L - 1]); hs[L - 1] = h; }
        int32_t best = -1, bestL = 1;
        for (int32_t L = lim; L >= 1; L--) {
            int64_t s = (int64_t)(hs[L - 1] & (uint64_t)mask);
            int32_t id;
            while ((id = table[s]) != -1) {
                if (len[id] == L && memcmp(blob + off[id], data + i, (size_t)L) == 0) { best = id; break; }
                s = (s + 1) & mask;
            }
            if (best != -1) { bestL = L; break; }
        }
        out[m++] = best;     /* single bytes are always present, so best != -1 */
        i += bestL;
    }
    return m;
}
"""


def _load_c_lib():
    """Compile (once, cached by source hash) and load the C helper; None if no compiler."""
    tag = hashlib.sha1(_C_SRC.encode()).hexdigest()[:10]
    cache = os.path.join(os.environ.get("NANOCHAT_BASE_DIR", tempfile.gettempdir()), "cache")
    for d in (cache, tempfile.gettempdir()):
        try:
            os.makedirs(d, exist_ok=True)
            so = os.path.join(d, f"curriculum_vocab_{tag}.so")
            if not os.path.exists(so):
                src = os.path.join(d, f"curriculum_vocab_{tag}.c")
                with open(src, "w") as f:
                    f.write(_C_SRC)
                tmp = f"{so}.{os.getpid()}"
                subprocess.run(["cc", "-O3", "-shared", "-fPIC", "-o", tmp, src], check=True, capture_output=True)
                os.replace(tmp, so)
            lib = ctypes.CDLL(so)
            break
        except Exception:
            lib = None
    if lib is None:
        return None
    p, i64, i32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32
    lib.build_table.argtypes = [p, p, p, i32, p, i64]
    lib.build_table.restype = None
    lib.encode.argtypes = [p, i64, p, p, p, p, i64, i32, p]
    lib.encode.restype = i64
    return lib


_LIB = False  # not tried yet


def get_lib():
    global _LIB
    if _LIB is False:
        _LIB = _load_c_lib()
    return _LIB


class CurriculumTokenizer:
    """Byte-level vocabulary 0..255 = raw bytes, 256 = <|bos|>, 257.. = learned merges (append-only)."""

    def __init__(self, tokens=None, stages=None, max_token_bytes=0, use_c=True):
        # tokens[i] = bytes of token i; BOS (256) has empty bytes. stages[i] = curriculum stage that introduced i.
        if tokens is None:
            tokens = [bytes([b]) for b in range(N_BYTES)] + [b""]
            stages = [0] * len(tokens)
        self.tokens = list(tokens)
        self.stages = list(stages) if stages is not None else [0] * len(self.tokens)
        assert len(self.tokens) == len(self.stages)
        self.max_token_bytes = max_token_bytes
        self.bos_token = "<|bos|>"
        self.bos_token_id = BOS_ID
        self.byte_level = True
        self._use_c = use_c
        self._build()

    # ---- construction / persistence -------------------------------------------------------------------
    def _build(self):
        self.maxlen = max(len(t) for t in self.tokens)
        self.index = {t: i for i, t in enumerate(self.tokens) if i != BOS_ID}
        self._lens_desc = sorted({len(t) for t in self.tokens if t}, reverse=True)
        self._c = None
        # The optional C helper has a fixed scratch buffer. Longer tokens use the
        # Python encoder, so this implementation detail never limits the vocabulary.
        lib = get_lib() if self._use_c and self.maxlen <= 4096 else None
        if lib is not None:
            blob = b"".join(self.tokens)
            lens = np.array([len(t) for t in self.tokens], dtype=np.int32)
            off = np.concatenate([[0], np.cumsum(lens[:-1], dtype=np.int64)]).astype(np.int64)
            size = 1 << max(10, int(2 * len(self.tokens) - 1).bit_length())
            table = np.empty(size, dtype=np.int32)
            blob_arr = np.frombuffer(blob, dtype=np.uint8)
            lib.build_table(blob_arr.ctypes.data, off.ctypes.data, lens.ctypes.data, len(self.tokens), table.ctypes.data, size - 1)
            self._c = (lib, blob_arr, off, lens, table, size - 1)

    @classmethod
    def from_dir(cls, path, use_c=True):
        with open(os.path.join(path, VOCAB_FILE)) as f:
            d = json.load(f)
        return cls([bytes.fromhex(h) for h in d["tokens"]], d["stages"], d.get("max_token_bytes", 0), use_c=use_c)

    def save(self, path):
        os.makedirs(path, exist_ok=True)
        tmp = os.path.join(path, VOCAB_FILE + ".tmp")
        with open(tmp, "w") as f:
            json.dump({"version": 1, "bos": BOS_ID, "max_token_bytes": self.max_token_bytes,
                       "tokens": [t.hex() for t in self.tokens], "stages": self.stages}, f)
        os.replace(tmp, os.path.join(path, VOCAB_FILE))

    def extended(self, new_tokens, stage):
        """A new tokenizer with `new_tokens` (list of bytes, none already present) appended."""
        for t in new_tokens:
            assert t not in self.index and len(t) >= 2 and (not self.max_token_bytes or len(t) <= self.max_token_bytes), t
        assert len(set(new_tokens)) == len(new_tokens)
        return CurriculumTokenizer(self.tokens + list(new_tokens), self.stages + [stage] * len(new_tokens),
                                   self.max_token_bytes, use_c=self._use_c)

    def reduced(self, target_size):
        """Keep a vocabulary prefix, preserving byte coverage, BOS, and token ids (paper sec. 3.1)."""
        if not BOS_ID + 1 <= target_size <= self.get_vocab_size():
            raise ValueError(f"target_size must be between {BOS_ID + 1} and {self.get_vocab_size()}")
        return CurriculumTokenizer(self.tokens[:target_size], self.stages[:target_size],
                                   self.max_token_bytes, use_c=self._use_c)

    # ---- HFTokenizer-compatible interface -------------------------------------------------------------
    def get_vocab_size(self):
        return len(self.tokens)

    def get_bos_token_id(self):
        return self.bos_token_id

    def encode_special(self, text):
        assert text in ("<|bos|>", "<s>"), f"unknown special token {text}"
        return self.bos_token_id

    def _encode_bytes(self, data):
        n = len(data)
        if n == 0:
            return []
        if self._c is not None:
            lib, blob, off, lens, table, mask = self._c
            arr = np.frombuffer(data, dtype=np.uint8)
            out = np.empty(n, dtype=np.int32)
            m = lib.encode(arr.ctypes.data, n, blob.ctypes.data, off.ctypes.data, lens.ctypes.data, table.ctypes.data, mask,
                           self.maxlen, out.ctypes.data)
            return out[:m].tolist()
        out, i, idx, lens = [], 0, self.index, self._lens_desc
        while i < n:
            for L in lens:
                if L <= n - i:
                    t = idx.get(data[i:i + L])
                    if t is not None:
                        out.append(t)
                        i += L
                        break
        return out

    def encode(self, text, prepend=None, append=None, num_threads=8):
        pre = None if prepend is None else (prepend if isinstance(prepend, int) else self.encode_special(prepend))
        app = None if append is None else (append if isinstance(append, int) else self.encode_special(append))
        single = isinstance(text, str)
        texts = [text] if single else text
        datas = [t.encode("utf-8") for t in texts]
        if self._c is not None and len(datas) > 1 and num_threads > 1:  # ctypes releases the GIL
            with ThreadPoolExecutor(num_threads) as ex:
                outs = list(ex.map(self._encode_bytes, datas))
        else:
            outs = [self._encode_bytes(d) for d in datas]
        for ids in outs:
            if pre is not None:
                ids.insert(0, pre)
            if app is not None:
                ids.append(app)
        return outs[0] if single else outs

    def __call__(self, *args, **kwargs):
        return self.encode(*args, **kwargs)

    def decode_bytes(self, ids):
        return b"".join(self.tokens[i] for i in ids)

    def decode(self, ids):
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    def token_bytes_list(self):
        return [len(t) for t in self.tokens]  # BOS has 0 bytes -> excluded from bpb

    def token_bytes(self, device="cpu"):
        import torch
        return torch.tensor(self.token_bytes_list(), dtype=torch.int32, device=device)


def load_tokenizer(path, **kw):
    """Tokenizer from a directory/file: a curriculum vocab dir, else an HF tokenizer.json."""
    if os.path.isdir(path) and os.path.exists(os.path.join(path, VOCAB_FILE)):
        return CurriculumTokenizer.from_dir(path)
    from nanochat.hf_tokenizer import HFTokenizer
    return HFTokenizer(path, **kw)
