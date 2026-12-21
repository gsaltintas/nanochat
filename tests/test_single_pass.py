"""Cover distributed tails, duplicate prevention, and checkpoint continuity."""
import json

import pyarrow as pa
import pyarrow.parquet as pq

from nanochat.single_pass import SinglePassMixture


class _Tokenizer:
    def __init__(self, copies):
        self.copies = copies

    def get_bos_token_id(self):
        return 0

    def encode(self, texts):
        return [[int(text)] * self.copies for text in texts]


def test_single_pass_union_and_exact_resume(tmp_path):
    documents = {"en": [11, 12, 13, 14, 15], "xx": [21, 22, 23]}
    manifest = {"config_sha256": "fixture", "languages": {}}
    for lang, ids in documents.items():
        path = tmp_path / f"{lang}.parquet"
        pq.write_table(pa.table({"text": list(map(str, ids)), "nbytes": [2] * len(ids)}),
                       path, row_group_size=2)
        manifest["languages"][lang] = {"pool": {"path": path}, "tier_docs": {"1": len(ids)}, "share": 0.5}

    for copies in (1, 5):
        tokenizer = _Tokenizer(copies)

        def new_loader(rank, state=None):
            return SinglePassMixture(tokenizer, manifest, 1, 4, rank, 2, 0, state=state, chunk_docs=2)

        labels = []
        for rank in range(2):
            loader = new_loader(rank)
            _, y, valid = loader.batch()
            labels.extend(y.flatten().tolist()[:valid])
            resumed = new_loader(rank, json.loads(json.dumps(loader.state_dict())))
            while True:
                x, y, valid = loader.batch()
                xr, yr, resumed_valid = resumed.batch()
                assert x.equal(xr) and y.equal(yr) and valid == resumed_valid
                assert loader.stats() == resumed.stats()
                assert (y.flatten()[valid:] == -1).all()
                labels.extend(y.flatten().tolist()[:valid])
                if not valid:
                    break
        assert sorted(x for x in labels if x) == sorted(x for ids in documents.values() for x in ids for _ in range(copies))
