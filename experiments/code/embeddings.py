"""Local E5 cosine similarity. Expects the quantized Xenova multilingual-e5-small export."""

import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from tokenizers import Tokenizer


def encode(path, data, bge=False):
    tokenizer = Tokenizer.from_file(str(path / ("bge-tokenizer.json" if bge else "tokenizer.json")))
    tokenizer.enable_truncation(max_length=32)
    tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    model = ort.InferenceSession(
        str(path / ("bge.onnx" if bge else "model.onnx")),
        opts,
        providers=["CPUExecutionProvider"],
    )
    query, queries = pd.factorize(("" if bge else "query: ") + data["query"])
    title, titles = pd.factorize(("" if bge else "passage: ") + data.title)

    def forward(texts):
        batch = tokenizer.encode_batch(texts)
        mask = np.array([b.attention_mask for b in batch], dtype=np.int64)
        ids = np.array([b.ids for b in batch], dtype=np.int64)
        feed = {
            "input_ids": ids,
            "attention_mask": mask,
            "token_type_ids": np.zeros_like(mask),
        }
        features = model.run(None, {k.name: feed[k.name] for k in model.get_inputs()})[0]
        vectors = (
            features
            if features.ndim == 2
            else (features[:, 0] if bge else (features * mask.astype("float32")[:, :, None]).sum(1))
        )
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)

    def embed(values):
        idx = np.argsort(values.str.len(), kind="stable")
        matrix = np.empty((len(values), 1024 if bge else 384), dtype=np.float32)
        start = time.time()
        for i in range(0, len(idx), 96):
            ids = idx[i : i + 96]
            matrix[ids] = forward(values[ids].tolist())
            if i % (960 if bge else 9600) == 0:
                print(i, len(idx), round(time.time() - start, 1), flush=True)
        return matrix

    q, t = embed(queries), embed(titles)
    return np.concatenate(
        [
            np.einsum("ij,ij->i", q[query[j : j + 4096]], t[title[j : j + 4096]])
            for j in range(0, len(data), 4096)
        ]
    )


if __name__ == "__main__":
    cache = Path(sys.argv[1])
    if "--bge" in sys.argv:
        data = pd.read_pickle(cache / "d4.pkl")
        ids = data.search_id.drop_duplicates().sample(n=256, random_state=42)
        sample = data[data.search_id.isin(ids)]
        np.savez(
            cache / "bge.npz",
            idx=sample.index.to_numpy(),
            scores=encode(cache, sample, True),
        )
        sys.exit(0)
    for day in (4, 3):
        data = pd.read_pickle(cache / f"d{day}.pkl")
        np.save(cache / f"e5-{day}.npy", encode(cache, data))
