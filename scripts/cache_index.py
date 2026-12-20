"""Precompute the CPU embeddings used on cold startup. Run from the repository root."""
from backend.custom_client import CustomClient, CACHE, index_key
from backend.library import load_library
import numpy as np


if __name__ == "__main__":
    client = CustomClient()
    passages = [entry.text for entry in load_library()]
    client.index(passages, use_cache=False)
    np.savez_compressed(CACHE, key=index_key(passages), vectors=client.vectors.numpy())
    print(f"Saved {len(passages)} vectors to {CACHE.name}")
