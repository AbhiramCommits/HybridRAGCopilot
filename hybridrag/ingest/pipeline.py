import glob
import os
import pickle
import re

import faiss
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from hybridrag.config import settings
from hybridrag.ingest.chunker import chunk_text
from hybridrag.ingest.rates import load_rate_chunks, load_rates
from hybridrag.ingest.structured import load_structured_chunks, seed_structured_data


def index_text(chunk) -> str:
    """The text that is searched: a passage needs its page title and headings for context."""
    return "\n".join([" > ".join([chunk.title, *chunk.heading_path]), chunk.content])


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers without the punctuation around them."""
    return re.findall(r"\w+(?:[.,&'-]\w+)*", text.lower())


def load_encoder(mode: str = "base"):
    if mode == "lora":
        if not os.path.exists(settings.LORA_MODEL_PATH):
            raise FileNotFoundError(f"No LoRA adapter in {settings.LORA_MODEL_PATH}. Run make train-lora first.")
        from peft import PeftModel
        from transformers import AutoModel, AutoTokenizer
        base_model = AutoModel.from_pretrained(settings.BASE_EMBEDDING_MODEL)
        model = PeftModel.from_pretrained(base_model, settings.LORA_MODEL_PATH)
        # Wrap in a simple encoder class
        class LoRAModelWrapper:
            def __init__(self, m, base_name):
                self.m = m
                self.tokenizer = AutoTokenizer.from_pretrained(base_name)
            def encode(self, sentences, **kwargs):
                import torch
                encoded = self.tokenizer(sentences, padding=True, truncation=True, return_tensors="pt")
                with torch.no_grad():
                    out = self.m(**encoded)
                    # Mean pooling
                    token_embeddings = out[0]
                    input_mask_expanded = encoded['attention_mask'].unsqueeze(-1).expand(token_embeddings.size()).float()
                    sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
                    sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
                    embeddings = sum_embeddings / sum_mask
                    # L2 normalize
                    embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
                return embeddings.cpu().numpy()
        return LoRAModelWrapper(model, settings.BASE_EMBEDDING_MODEL)
    return SentenceTransformer(settings.BASE_EMBEDDING_MODEL)

def ingest_all(mode: str = "base"):
    print(f"Starting ingestion pipeline with embedding mode: {mode}")
    real = settings.CORPUS == "real"
    if real:
        load_rates()
    else:
        seed_structured_data()

    # 1. Load unstructured documents
    folder = "data/real/handbook" if real else "data/corpus"
    doc_paths = sorted(glob.glob(os.path.join(folder, "*.md")))
    if not doc_paths:
        raise FileNotFoundError(f"No documents in {folder}. Run the fetch or seed script first.")
    all_chunks = []
    doc_count = 0

    for path in doc_paths:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        doc_id = os.path.basename(path).replace(".md", "").replace("__", "/")
        chunks = chunk_text(text, doc_id, {}, settings.CHUNK_WORDS, settings.CHUNK_OVERLAP)
        all_chunks.extend(chunks)
        doc_count += 1

    # 2. Load structured chunks
    structured_chunks = load_rate_chunks() if real else load_structured_chunks()
    all_chunks.extend(structured_chunks)
    structured_row_count = len(structured_chunks)

    print(f"Loaded {doc_count} unstructured documents and {structured_row_count} structured rows.")
    print(f"Total chunks to index: {len(all_chunks)}")

    # 3. Generate embeddings
    encoder = load_encoder(mode)
    contents = [index_text(c) for c in all_chunks]

    # Handle different encoder return types
    if hasattr(encoder, "encode"):
        embeddings = encoder.encode(contents, show_progress_bar=False, convert_to_numpy=True)
    else:
        embeddings = encoder.encode(contents, show_progress_bar=False)

    # Ensure L2 normalized for IndexFlatIP (cosine similarity)
    faiss.normalize_L2(embeddings)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    # Save FAISS index
    faiss.write_index(index, settings.FAISS_INDEX_PATH)

    # Save chunks store as Parquet
    df_chunks = pd.DataFrame([c.model_dump() for c in all_chunks])
    df_chunks.to_parquet(settings.CHUNKS_STORE_PATH, index=False)

    # Save BM25 corpus pickle (tokenized)
    tokenized_corpus = [tokenize(text) for text in contents]
    bm25 = BM25Okapi(tokenized_corpus)
    with open(settings.BM25_STORE_PATH, "wb") as f:
        pickle.dump({"bm25": bm25, "chunk_ids": [c.chunk_id for c in all_chunks]}, f)

    print(f"Ingestion complete! Indexed {doc_count} docs, {structured_row_count} rows, {len(all_chunks)} total chunks.")
    return doc_count, structured_row_count, len(all_chunks)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="base", choices=["base", "lora"])
    args = parser.parse_args()
    ingest_all(args.mode)
