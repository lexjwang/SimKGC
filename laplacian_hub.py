import os
import numpy as np
import torch
import torch.nn.functional as F

from config import args
from dict_hub import get_entity_dict
from logger_config import logger

_laplacian_id2row = None
_laplacian_vectors = None


def _ensure_loaded():
    global _laplacian_id2row, _laplacian_vectors
    if _laplacian_id2row is not None or not args.laplacian_path:
        return
    if not os.path.exists(args.laplacian_path):
        raise FileNotFoundError('Laplacian file {} not found'.format(args.laplacian_path))
    data = np.load(args.laplacian_path, allow_pickle=True)
    entity_ids = data['entity_ids']
    vectors = data['vectors'].astype(np.float32)
    _laplacian_vectors = vectors
    _laplacian_id2row = {}
    for row_idx, entity_id in enumerate(entity_ids.tolist()):
        _laplacian_id2row[str(entity_id)] = row_idx
    logger.info('Load Laplacian embeddings from %s with dim %d', args.laplacian_path, vectors.shape[1])


def get_laplacian_tensor(entity_dict=None) -> torch.tensor:
    """
    Build a Laplacian tensor aligned with the provided entity dict.
    """
    _ensure_loaded()
    if _laplacian_id2row is None:
        return None
    entity_dict = entity_dict or get_entity_dict()
    lap_dim = _laplacian_vectors.shape[1]
    lap_tensor = torch.zeros(len(entity_dict), lap_dim, dtype=torch.float32)
    missing = 0
    for idx, entity_ex in enumerate(entity_dict.entity_exs):
        row_idx = _laplacian_id2row.get(entity_ex.entity_id)
        if row_idx is None:
            missing += 1
            continue
        lap_tensor[idx] = torch.from_numpy(_laplacian_vectors[row_idx])
    if missing > 0:
        logger.warning('Missing Laplacian vectors for %d entities, filled with zeros.', missing)
    lap_tensor = F.normalize(lap_tensor, dim=1)
    return lap_tensor
