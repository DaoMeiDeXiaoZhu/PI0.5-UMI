"""Explicit source-mass sampling for aggregated offline datasets."""
import hashlib
import json
from pathlib import Path

import torch


def make_group_sampler(dataset, path, allowed_indices=None):
    if dataset.episodes is not None:
        raise ValueError('Group sampling requires the complete prepared training dataset')
    document = json.loads(Path(path).read_text())
    info_hash = hashlib.sha256((Path(dataset.root) / 'meta/info.json').read_bytes()).hexdigest()
    if document['info_sha256'] != info_hash or document['num_frames'] != len(dataset):
        raise ValueError('Sampling plan belongs to a different dataset')
    allowed = torch.ones(len(dataset), dtype=torch.bool)
    if allowed_indices is not None:
        allowed[:] = False
        allowed[allowed_indices] = True
    weights = torch.zeros(len(dataset), dtype=torch.double)
    cursor = 0
    for group in document['groups']:
        start, end, mass = group['start'], group['end'], group['mass']
        if type(start) is not int or type(end) is not int or not cursor == start < end <= len(dataset):
            raise ValueError('Sampling groups must partition the dataset in order')
        if not 0 < mass < float('inf'):
            raise ValueError('Sampling mass must be positive and finite')
        count = int(allowed[start:end].sum())
        if not count:
            raise ValueError('No eligible training frames in sampling group')
        weights[start:end] = allowed[start:end].double() * mass / count
        cursor = end
    if cursor != len(dataset):
        raise ValueError('Sampling groups do not cover the complete dataset')
    return torch.utils.data.WeightedRandomSampler(weights, int(allowed.sum()), replacement=True)
