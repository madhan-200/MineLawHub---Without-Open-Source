"""CPU inference using only the included tokenizer and custom Transformer weights."""
from hashlib import sha256
from pathlib import Path

import numpy as np

import torch
from torch.nn.functional import normalize

if __package__:
    from .train_bpe_tokenizer import BPETokenizer
    from . import transformer_models as models
else:  # Standalone training and embedding scripts
    from train_bpe_tokenizer import BPETokenizer
    import transformer_models as models

HERE = Path(__file__).resolve().parent


CACHE = HERE / "provisions.npz"


def index_key(passages):
    """Only reuse vectors for this encoder, tokenizer and ordered passage list."""
    digest = sha256(b"minelawhub-encoder-v1")
    for name in ("transformer_encoder.pth", "bpe_tokenizer.json", "transformer_models.py",
                 "train_bpe_tokenizer.py", "custom_client.py"):
        digest.update((HERE / name).read_bytes())
    for text in passages:
        digest.update(b"\0" + text.encode("utf-8"))
    return digest.hexdigest()


class CustomClient:
    def __init__(self):
        torch.set_num_threads(1)
        self.tokenizer = BPETokenizer.load(HERE / "bpe_tokenizer.json")
        self.encoder = self._load(models.create_encoder, "transformer_encoder.pth")
        self.intent = self._load(models.create_intent_classifier, "transformer_intent.pth")
        self.reranker = self._load(models.create_reranker, "reranker.pth")

    def _load(self, factory, filename):
        # Map weights once and avoid allocating a second copy of every parameter.
        state = torch.load(HERE / filename, map_location="cpu", weights_only=True, mmap=True)
        with torch.device("meta"):
            model = factory(self.tokenizer.vocab_size)
        model.load_state_dict(state, assign=True)
        return model.eval()

    def _batch(self, rows, limit=128):
        pad = self.tokenizer.pad_id
        width = max(1, min(limit, max(map(len, rows))))
        ids = torch.tensor([row[:width] + [pad] * max(0, width - len(row)) for row in rows],
                           dtype=torch.long)
        return ids, (ids != pad).float()

    @torch.inference_mode()
    def classify_intent(self, query):
        ids, mask = self._batch([self.tokenizer.encode(query)], limit=64)
        return ("static_law", "general_query")[self.intent(ids, mask).argmax().item()]

    @torch.inference_mode()
    def embed(self, texts):
        ids, mask = self._batch([self.tokenizer.encode(t[:600]) for t in texts])
        return normalize(self.encoder.get_embedding(ids, mask))

    def get_embedding(self, text):
        return self.embed([text])[0].tolist()

    @torch.inference_mode()
    def index(self, passages, use_cache=True):
        if use_cache and CACHE.is_file():
            with np.load(CACHE, allow_pickle=False) as data:
                if data["key"].item() == index_key(passages):
                    matrix = data["vectors"]
                    if matrix.shape == (len(passages), 256) and matrix.dtype == np.float32:
                        self.vectors = torch.from_numpy(matrix)
                        return
        self.vectors = torch.cat([self.embed(passages[i:i + 8])
                                  for i in range(0, len(passages), 8)])

    @torch.inference_mode()
    def similarities(self, query):
        return (self.vectors @ self.embed([query])[0]).tolist()

    @torch.inference_mode()
    def rerank(self, query, passages):
        pairs = [self.tokenizer.encode_pair(query[:220], passage[:340]) for passage in passages]
        return self.reranker(*self._batch(pairs)).tolist()

    @torch.inference_mode()
    def generate_with_transformer(self, query, context):
        """Experimental free generation. Never use unverified output as statutory text."""
        decoder = self._load(models.create_decoder, "transformer_decoder.pth")
        memory = self.encoder(*self._batch([self.tokenizer.encode(query + " " + context[:300])]))
        ids = decoder.generate(memory=memory, sos_id=self.tokenizer.sos_id,
                               eos_id=self.tokenizer.eos_id, max_len=200, temperature=0.7, top_k=50)
        return self.tokenizer.decode(ids).strip()
