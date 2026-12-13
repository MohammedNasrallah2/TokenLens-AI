"""Local, revision-pinned MiniLM embeddings and an exact-prompt cache."""

import hashlib
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np


MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MAX_TOKENS = 256
DIMENSIONS = 384
EMBEDDING_COLUMNS = tuple(f"semantic_{index:03}" for index in range(DIMENSIONS))
ENCODING_ID = f"{MODEL}@{REVISION}:fp32:head-{MAX_TOKENS}:mean-l2:v1"
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/processed/minilm_phase06c"


def prepare_encoder():
    from huggingface_hub import hf_hub_download

    directory = CACHE / REVISION
    for filename in ("tokenizer.json", "onnx/model.onnx"):
        hf_hub_download(MODEL, filename, revision=REVISION, local_dir=directory, token=False)


def mean_pool(hidden, mask):
    """Attention-masked mean followed by L2 normalization."""
    active = np.asarray(mask, dtype=np.float32)[..., None]
    pooled = (hidden * active).sum(axis=1) / np.maximum(active.sum(axis=1), 1)
    scale = np.linalg.norm(pooled, axis=1, keepdims=True)
    return (pooled / np.maximum(scale, 1e-12)).astype(np.float32)


def prompt_key(text):
    return hashlib.sha256((ENCODING_ID + "\0" + text).encode("utf-8")).hexdigest()


class MiniLMEncoder:
    def __init__(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        directory = CACHE / REVISION
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=MAX_TOKENS, direction="right")
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("[PAD]"))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(directory / "onnx/model.onnx"), sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.inputs = {value.name for value in self.session.get_inputs()}

    def encode(self, prompts):
        encoded = self.tokenizer.encode_batch(prompts)
        mask = np.array([value.attention_mask for value in encoded], dtype=np.int64)
        inputs = {
            "input_ids": np.array([value.ids for value in encoded], dtype=np.int64),
            "attention_mask": mask,
            "token_type_ids": np.array([value.type_ids for value in encoded], dtype=np.int64),
        }
        hidden, = self.session.run(["last_hidden_state"], {key: inputs[key] for key in self.inputs})
        return mean_pool(hidden, mask), [bool(value.overflowing) for value in encoded]

    def cached(self, prompts, *, cache_path=None, batch_size=16):
        """Encode each exact prompt at most once per model revision and policy."""
        path = cache_path or CACHE / "vectors.sqlite3"
        path.parent.mkdir(parents=True, exist_ok=True)
        unique = {text: prompt_key(text) for text in dict.fromkeys(prompts)}
        vectors, truncated = {}, {}
        with closing(sqlite3.connect(path)) as database:
            database.execute(
                "CREATE TABLE IF NOT EXISTS embeddings "
                "(key TEXT PRIMARY KEY, vector BLOB NOT NULL, truncated INTEGER NOT NULL)"
            )
            missing = []
            for text, key in unique.items():
                entry = database.execute(
                    "SELECT vector, truncated FROM embeddings WHERE key = ?", (key,)
                ).fetchone()
                if entry is None:
                    missing.append(text)
                else:
                    vectors[text] = np.frombuffer(entry[0], dtype="<f4")
                    truncated[text] = bool(entry[1])
            missing.sort(key=len)
            for start in range(0, len(missing), batch_size):
                batch = missing[start:start + batch_size]
                values, flags = self.encode(batch)
                if values.shape != (len(batch), DIMENSIONS) or not np.isfinite(values).all():
                    raise ValueError("Invalid embedding shape or values.")
                database.executemany(
                    "INSERT OR IGNORE INTO embeddings VALUES (?, ?, ?)",
                    [(unique[text], vector.astype("<f4", copy=False).tobytes(), int(flag))
                     for text, vector, flag in zip(batch, values, flags, strict=True)],
                )
                database.commit()
                vectors.update(zip(batch, values, strict=True))
                truncated.update(zip(batch, flags, strict=True))
        return np.stack([vectors[text] for text in prompts]), {
            "unique_prompts": len(unique), "computed_prompts": len(missing),
            "truncated_unique_prompts": sum(truncated.values()),
        }
