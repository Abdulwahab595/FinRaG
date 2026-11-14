"""Encode filing chunks with a pinned Sentence Transformer on the CPU."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from huggingface_hub import snapshot_download
from sentence_transformers import SentenceTransformer


MODEL_FILES = (
    'config.json', 'config_sentence_transformers.json', 'modules.json',
    'sentence_bert_config.json', 'tokenizer.json', 'tokenizer_config.json',
    'special_tokens_map.json', 'vocab.txt', '1_Pooling/config.json', 'model.safetensors',
)


def load_model(settings):
    model_dir = Path('.model-cache') / settings['revision']
    if not all((model_dir / filename).is_file() for filename in MODEL_FILES):
        snapshot_download(settings['model_id'], revision=settings['revision'],
                          allow_patterns=MODEL_FILES, local_dir=model_dir)

    digest = hashlib.sha256()
    with (model_dir / 'model.safetensors').open('rb') as weights:
        for block in iter(lambda: weights.read(1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != settings['weights_sha256']:
        raise ValueError(f'Model weights checksum mismatch in {model_dir}')

    model = SentenceTransformer(str(model_dir), device='cpu', local_files_only=True,
                                model_kwargs={'use_safetensors': True})
    capacity = model[0].auto_model.config.max_position_embeddings
    if not 0 < settings['max_seq_length'] <= capacity:
        raise ValueError(f'MiniLM supports up to {capacity} tokens per input')
    model.max_seq_length = settings['max_seq_length']
    model.tokenizer.model_max_length = model.max_seq_length
    return model


def embedding_text(chunk):
    filing = f"{chunk['company']} ({chunk['ticker']}) FY{chunk['fiscal_year']} {chunk['form']}"
    return f"{filing}\n{chunk['text']}"


def main():
    settings = yaml.safe_load(Path('params.yaml').read_text(encoding='utf-8'))['embedding']
    directory = Path('data/processed')
    with (directory / 'filing_chunks.jsonl').open(encoding='utf-8') as source:
        chunks = [json.loads(line) for line in source]
    ids = [chunk['chunk_id'] for chunk in chunks]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('Expected at least one chunk and a unique ID for each chunk')

    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = load_model(settings)
    texts = [embedding_text(chunk) for chunk in chunks]
    lengths = model.tokenizer(texts, truncation=False, padding=False, return_length=True)['length']
    longest = max(lengths)
    if longest > model.max_seq_length:
        chunk_id = ids[lengths.index(longest)]
        raise ValueError(f'{chunk_id} uses {longest} tokens and exceeds the {model.max_seq_length}-token limit')

    print(f'Encoding {len(texts)} chunks (longest input: {longest} tokens)', flush=True)
    vectors = model.encode(texts, batch_size=settings['batch_size'], normalize_embeddings=True)
    expected_shape = (len(ids), model.get_sentence_embedding_dimension())
    if vectors.shape != expected_shape or not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5):
        raise ValueError('The model did not return one finite, normalized vector per chunk')

    output = directory / 'filing_embeddings.npz'
    temporary = output.with_suffix('.tmp')
    try:
        with temporary.open('wb') as stream:
            np.savez(stream, chunk_ids=ids, vectors=vectors, model_id=settings['model_id'],
                     model_revision=settings['revision'], max_seq_length=model.max_seq_length)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f'Wrote {vectors.shape[0]} vectors with {vectors.shape[1]} dimensions to {output}')


if __name__ == '__main__':
    main()
