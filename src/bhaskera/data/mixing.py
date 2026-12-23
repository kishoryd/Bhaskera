"""data.mix as a Ray dataset; what is read, and in which order, is decided in bhaskera/datamix.py."""
from __future__ import annotations

import logging

import ray.data

from bhaskera import datamix

logger = logging.getLogger(__name__)
PIECE_ROWS = 1024            # rows mixed together at a time


def load_mix(cfg, world_size: int = 1) -> ray.data.Dataset:
    """The mixed training data. Every dataset is checked against the recipe like a single one."""
    from .tokenize import _compute_num_partitions, _note_prompt_loss, _validate_tokenized_cache
    mix = datamix.entries(cfg.data.mix)
    paths = [e["path"] for e in mix]
    datamix.check_together(paths)
    for p in paths:
        _validate_tokenized_cache(p, cfg)
        _note_prompt_loss(p, cfg)
    groups = [datamix.row_groups(p) for p in paths]
    steps = datamix.plan(mix, [sum(n for _, _, n in g) for g in groups])
    for line in datamix.describe(steps):
        logger.info(f"mixed data: {line}")
    sources = [{"groups": g, "rows": s["rows"], "take": s["take"]} for g, s in zip(groups, steps)]
    total = sum(s["take"] for s in steps)
    partitions = _compute_num_partitions(cfg, world_size)
    parts = max(1, min(total, max(partitions, total // PIECE_ROWS)))
    columns = [c for c in datamix._columns(paths[0]) if c != "position_ids"]
    seed = int(getattr(cfg.training, "seed", 42) or 0)

    def read(batch):
        return datamix.piece(sources, int(batch["part"][0]), parts, seed, columns)

    ds = ray.data.from_items([{"part": i} for i in range(parts)], override_num_blocks=min(parts, 4 * partitions))
    return ds.map_batches(read, batch_size=1, batch_format="numpy").repartition(partitions)
