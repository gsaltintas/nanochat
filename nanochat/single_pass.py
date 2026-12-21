"""Finite, resumable byte-share mixture over disjoint Parquet row groups."""
from collections import deque
import random

import numpy as np
import pyarrow.parquet as pq
import torch


class _Language:
    def __init__(self, name, entry, rank, world, seed, state):
        self.share = entry["share"]
        self.file = pq.ParquetFile(entry["pool"]["path"])
        remaining = entry["tier_docs"]["1"]
        groups = []
        for group in range(self.file.num_row_groups):
            if remaining == 0:
                break
            size = min(remaining, self.file.metadata.row_group(group).num_rows)
            if size:
                groups.append((group, size))
            remaining -= size
        if remaining != 0:
            raise ValueError(f"Manifest row count exceeds {name}'s Parquet file")
        random.Random(f"{seed}|{name}").shuffle(groups)
        self.groups = groups[rank::world]
        self.group, self.row, self.bytes_drawn = state or (0, 0, 0)
        self.rows = None

    @property
    def exhausted(self):
        return self.group == len(self.groups)

    def draw(self):
        if self.rows is None:
            group, count = self.groups[self.group]
            table = self.file.read_row_group(group, columns=["text", "nbytes"]).slice(0, count)
            self.rows = list(zip(table.column("text").to_pylist(), table.column("nbytes").to_pylist()))
        text, nbytes = self.rows[self.row]
        self.row += 1
        self.bytes_drawn += nbytes
        if self.row == len(self.rows):
            self.group += 1
            self.row = 0
            self.rows = None
        return text, nbytes


class SinglePassMixture:
    def __init__(self, tokenizer, manifest, B, T, rank, world, seed, state=None, chunk_docs=64):
        self.tokenizer = tokenizer
        self.shape = (B, T)
        self.width = B * T
        self.bos = tokenizer.get_bos_token_id()
        self.chunk_docs = chunk_docs
        self.identity = [manifest["config_sha256"], rank, world, seed]
        if state is not None and state.get("single_pass_identity") != self.identity:
            raise ValueError("Single-pass checkpoint manifest, rank, world size or seed changed")
        state = state or {}
        languages = manifest["languages"]
        self.langs = {l: _Language(l, e, rank, world, seed, state.get("cursors", {}).get(l))
                      for l, e in languages.items()}
        self.active = [l for l, reader in self.langs.items() if not reader.exhausted]
        self.buffer = np.asarray(state.get("buffer", []), dtype=np.int64)
        self.head = state.get("head", 0)
        self.pending = deque(state.get("pending", []))
        self.counts = {key: dict(state.get(key, dict.fromkeys(languages, 0))) for key in
                       ("bytes_consumed", "tokens_consumed", "docs_consumed")}
        self.epochs = dict.fromkeys(languages, 1)

    def _refill(self):
        picked = []
        for _ in range(self.chunk_docs):
            if not self.active:
                break
            lang = min(self.active, key=lambda l: self.langs[l].bytes_drawn / self.langs[l].share)
            reader = self.langs[lang]
            text, nbytes = reader.draw()
            picked.append((lang, text, nbytes))
            if reader.exhausted:
                self.active.remove(lang)
        tokens = [self.buffer]
        end = self.head + len(self.buffer) - 1
        for (lang, _, nbytes), ids in zip(picked, self.tokenizer.encode([d[1] for d in picked]), strict=True):
            if not ids:
                raise ValueError(f"Empty encoding for a document in {lang}")
            doc = np.asarray([self.bos, *ids], dtype=np.int64)
            end += len(doc)
            self.pending.append((end, lang, nbytes, len(doc)))
            tokens.append(doc)
        self.buffer = np.concatenate(tokens)

    def batch(self):
        while len(self.buffer) <= self.width and self.active:
            self._refill()
        valid = min(self.width, max(0, len(self.buffer) - 1))
        x = np.full(self.width, self.bos, dtype=np.int64)
        y = np.full(self.width, -1, dtype=np.int64)
        x[:valid] = self.buffer[:valid]
        y[:valid] = self.buffer[1:valid + 1]
        self.buffer = self.buffer[valid:]
        self.head += valid
        # Credit a document only after its final target enters training.
        while self.pending and self.pending[0][0] <= self.head:
            _, lang, nbytes, n_tokens = self.pending.popleft()
            self.counts["bytes_consumed"][lang] += nbytes
            self.counts["tokens_consumed"][lang] += n_tokens
            self.counts["docs_consumed"][lang] += 1
        return torch.from_numpy(x.reshape(self.shape)), torch.from_numpy(y.reshape(self.shape)), valid

    def stats(self):
        return {**self.counts, "epochs": self.epochs}

    def state_dict(self):
        # Retain the already encoded suffix, including any partially consumed document.
        return {**{k: dict(v) for k, v in self.stats().items()}, "single_pass_identity": self.identity,
                "cursors": {l: [r.group, r.row, r.bytes_drawn] for l, r in self.langs.items()},
                "buffer": self.buffer.tolist(), "pending": list(self.pending), "head": self.head}
