import argparse
import json
import os
from typing import Dict, Iterable, List, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

from logger_config import logger
from triplet import EntityDict


def _load_triples(train_path: str) -> Iterable[Tuple[str, str]]:
    """
    Load triples from either a json file produced by preprocess.py
    or the raw tab separated txt files shipped with each dataset.
    """
    if train_path.endswith('.json'):
        examples = json.load(open(train_path, 'r', encoding='utf-8'))
        for ex in examples:
            yield ex['head_id'], ex['tail_id']
    else:
        with open(train_path, 'r', encoding='utf-8') as reader:
            for line in reader:
                line = line.strip()
                if not line:
                    continue
                head_id, _, tail_id = line.split('\t')
                yield head_id, tail_id


def _build_adjacency(num_entities: int,
                     entity2idx: Dict[str, int],
                     triples: Iterable[Tuple[str, str]]) -> sp.csr_matrix:
    rows: List[int] = []
    cols: List[int] = []
    data: List[float] = []

    for head_id, tail_id in triples:
        if head_id not in entity2idx or tail_id not in entity2idx or head_id == tail_id:
            continue
        head_idx = entity2idx[head_id]
        tail_idx = entity2idx[tail_id]

        # Undirected edges so we insert two entries
        rows.extend([head_idx, tail_idx])
        cols.extend([tail_idx, head_idx])
        data.extend([1.0, 1.0])

    adjacency = sp.coo_matrix((data, (rows, cols)),
                              shape=(num_entities, num_entities))
    adjacency.sum_duplicates()
    return adjacency.tocsr()


def _normalized_laplacian(adjacency: sp.csr_matrix) -> sp.csr_matrix:
    degree = np.asarray(adjacency.sum(axis=1)).flatten()
    deg_inv_sqrt = np.zeros_like(degree)
    non_zero_mask = degree > 0
    deg_inv_sqrt[non_zero_mask] = np.power(degree[non_zero_mask], -0.5)

    d_mat = sp.diags(deg_inv_sqrt)
    identity = sp.eye(adjacency.shape[0], format='csr')
    normalized_adj = d_mat @ adjacency @ d_mat
    return identity - normalized_adj


def _compute_laplacian_embeddings(laplacian: sp.csr_matrix, k: int) -> np.ndarray:
    if k >= laplacian.shape[0]:
        raise ValueError('k must be smaller than the number of entities')
    vals, vecs = eigsh(laplacian, k=k, which='SM')
    logger.info('Smallest eigenvalues: %s', vals)
    return vecs.astype(np.float32)


def _default_output_path(train_path: str, k: int) -> str:
    base_dir = os.path.dirname(train_path)
    os.makedirs(base_dir, exist_ok=True)
    return os.path.join(base_dir, f'laplacian_vectors_k{k}.npz')


def main():
    parser = argparse.ArgumentParser(
        description='Build normalized graph Laplacian embeddings from training triples.')
    parser.add_argument('--train-path', required=True, type=str,
                        help='Path to the training triples (either *.txt or *.txt.json).')
    parser.add_argument('--entities-path', default='', type=str,
                        help='Path to entities.json. Default: same directory as train-path.')
    parser.add_argument('--num-eigenvectors', default=64, type=int,
                        help='Number of eigenvectors to keep.')
    parser.add_argument('--output-path', default='', type=str,
                        help='Where to save the Laplacian vectors (npz).')
    args = parser.parse_args()

    if args.num_eigenvectors <= 0:
        raise ValueError('num-eigenvectors must be positive')

    if not os.path.exists(args.train_path):
        raise FileNotFoundError(f'{args.train_path} not found')

    entity_dir = os.path.dirname(args.entities_path) if args.entities_path \
        else os.path.dirname(args.train_path)
    entities_path = args.entities_path or os.path.join(entity_dir, 'entities.json')

    if args.entities_path and not os.path.exists(entities_path):
        raise FileNotFoundError(f'{entities_path} not found')

    triples = list(_load_triples(args.train_path))
    logger.info('Loaded %d training triples from %s', len(triples), args.train_path)

    if os.path.exists(entities_path):
        entity_dict = EntityDict(entity_dict_dir=os.path.dirname(entities_path))
        entity_ids = [ex.entity_id for ex in entity_dict.entity_exs]
        entity2idx = entity_dict.entity2idx
        logger.info('Loaded %d entities from %s', len(entity_ids), entities_path)
    else:
        logger.warning('entities.json not found, deriving entity vocabulary from triples.')
        entity_ids = sorted({eid for triple in triples for eid in triple})
        entity2idx = {eid: idx for idx, eid in enumerate(entity_ids)}
        logger.info('Derived %d entities directly from training triples', len(entity_ids))

    adjacency = _build_adjacency(len(entity_ids), entity2idx, triples)
    logger.info('Adjacency matrix has %d non-zero entries', adjacency.nnz)

    laplacian = _normalized_laplacian(adjacency)
    logger.info('Constructed normalized Laplacian with shape %s', laplacian.shape)

    laplacian_vectors = _compute_laplacian_embeddings(laplacian, args.num_eigenvectors)

    output_path = args.output_path or _default_output_path(args.train_path, args.num_eigenvectors)
    np.savez_compressed(output_path, entity_ids=np.array(entity_ids), vectors=laplacian_vectors)
    logger.info('Saved Laplacian vectors with shape %s to %s', laplacian_vectors.shape, output_path)


if __name__ == '__main__':
    main()
