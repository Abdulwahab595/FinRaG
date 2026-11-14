"""Fine-tune MiniLM and register the evaluated checkpoint with MLflow."""

import hashlib
from collections import defaultdict
from pathlib import Path

import mlflow
import mlflow.sentence_transformers
import numpy as np
import torch
import yaml
from sentence_transformers.losses import MultipleNegativesRankingLoss

from embed import embedding_text, load_model
from evaluate import TOP_K, setup_tracking
from prepare_training import OUTPUT, VALIDATION, load_rows
from retrieval import read_dataset


REGISTERED_MODEL = 'FinRaG-MiniLM'


def fine_tune(model, pairs, chunks, settings):
    by_filing = defaultdict(list)
    for pair in pairs:
        chunk = chunks[pair['positive_chunk_id']]
        by_filing[chunk['document_id']].append((pair['question'], embedding_text(chunk)))

    batch_size = settings['batch_size']
    if batch_size < 2 or not by_filing or any(len(rows) % batch_size for rows in by_filing.values()):
        raise ValueError('Training needs at least two pairs per batch and complete batches for each filing')

    random = torch.Generator().manual_seed(settings['seed'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['learning_rate'])
    objective = MultipleNegativesRankingLoss(model)
    model.train()
    for epoch in range(1, settings['epochs'] + 1):
        losses = []
        # Within a filing, each passage answers a different question about the same company and year.
        for rows in by_filing.values():
            order = torch.randperm(len(rows), generator=random).tolist()
            for start in range(0, len(order), batch_size):
                questions, passages = zip(*(rows[index] for index in order[start:start + batch_size]))
                features = [model.tokenize(list(questions)), model.tokenize(list(passages))]
                optimizer.zero_grad()
                loss = objective(features, None)
                if not torch.isfinite(loss):
                    raise ValueError('Training loss is not finite')
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
        mean_loss = sum(losses) / len(losses)
        mlflow.log_metric('train_loss', mean_loss, step=epoch)
        print(f'Epoch {epoch}: train loss {mean_loss:.4f}', flush=True)
    model.eval()


def validate(model, vectors, chunks, cases):
    """Rank the entire company/year scope by cosine similarity for both models."""
    if vectors.shape != (len(chunks), model.get_sentence_embedding_dimension()):
        raise ValueError('Validation expects one vector per filing chunk')
    by_scope = defaultdict(list)
    for index, chunk in enumerate(chunks):
        by_scope[chunk['ticker'], int(chunk['fiscal_year'])].append(index)

    queries = model.encode([case['question'] for case in cases], normalize_embeddings=True)
    results = []
    for case, query in zip(cases, queries):
        expected = case['expected_chunk_id']
        candidates = np.asarray(by_scope[case['ticker'], case['fiscal_year']], dtype=int)
        scores = vectors[candidates] @ query
        ordered = candidates[np.argsort(-scores, kind='stable')]
        ranked = [chunks[index]['chunk_id'] for index in ordered]
        rank = ranked.index(expected) + 1
        results.append({'question_id': case['id'], 'expected_chunk_id': expected, 'rank': rank,
                        'top_chunk_ids': ranked[:TOP_K]})
    ranks = [result['rank'] for result in results]
    total = len(ranks)
    return {
        'hit_at_1': ranks.count(1) / total,
        f'hit_at_{TOP_K}': sum(rank <= TOP_K for rank in ranks) / total,
        'mrr': sum(1 / rank for rank in ranks) / total,
    }, results


def main():
    config = yaml.safe_load(Path('params.yaml').read_text(encoding='utf-8'))
    embedding, training = config['embedding'], config['training']
    if training['epochs'] < 1 or training['learning_rate'] <= 0:
        raise ValueError('Set a positive epoch count and learning rate')
    pairs, cases = load_rows(OUTPUT), load_rows(VALIDATION)
    if not cases or {pair['positive_chunk_id'] for pair in pairs} & {case['expected_chunk_id'] for case in cases}:
        raise ValueError('Training and validation must have separate target passages')
    chunks, baseline_vectors = read_dataset(embedding)
    by_id = {chunk['chunk_id']: chunk for chunk in chunks}
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(training['seed'])
    model = load_model(embedding)

    setup_tracking('FinRaG fine-tuning')
    with mlflow.start_run(run_name='MiniLM fine-tuning') as run:
        mlflow.log_params({**training, 'base_model': embedding['model_id'],
                           'base_revision': embedding['revision'], 'loss': 'MultipleNegativesRankingLoss',
                           'training_pairs': len(pairs), 'validation_questions': len(cases),
                           'training_sha256': hashlib.sha256(OUTPUT.read_bytes()).hexdigest(),
                           'validation_sha256': hashlib.sha256(VALIDATION.read_bytes()).hexdigest(),
                           'candidate_scope': 'ticker,fiscal_year'})
        baseline, baseline_rows = validate(model, baseline_vectors, chunks, cases)
        print(f'Pretrained validation: {baseline}', flush=True)
        fine_tune(model, pairs, by_id, training)
        print(f'Encoding {len(chunks)} passages with the trained checkpoint', flush=True)
        vectors = model.encode([embedding_text(chunk) for chunk in chunks],
                               batch_size=embedding['batch_size'], normalize_embeddings=True)
        trained, trained_rows = validate(model, vectors, chunks, cases)
        print(f'Fine-tuned validation: {trained}', flush=True)
        for name, metrics in (('pretrained', baseline), ('fine_tuned', trained)):
            mlflow.log_metrics({f'{name}_{key}': value for key, value in metrics.items()})
        mlflow.log_dict({'pretrained': baseline_rows, 'fine_tuned': trained_rows}, 'validation_ranks.json')
        info = mlflow.sentence_transformers.log_model(
            model, name='finrag-minilm', inference_config={'normalize_embeddings': True},
            input_example=[cases[0]['question']],
            pip_requirements=['sentence-transformers==5.1.2', 'transformers==4.57.1',
                              'torch==2.7.1', 'numpy==2.2.6'],
        )
        version = mlflow.register_model(info.model_uri, REGISTERED_MODEL,
                                        tags={'base_revision': embedding['revision'],
                                              'validation_hit_at_5': str(trained['hit_at_5'])})
    print(f'MLflow run: {run.info.run_id}')
    print(f'Registered models:/{REGISTERED_MODEL}/{version.version}')


if __name__ == '__main__':
    main()
