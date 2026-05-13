import unittest

from llm_slim.phases.head_pruning import HeadScore, select_heads_to_prune
from llm_slim.phases.layer_removal import BIResult, select_layers_to_remove


class LayerRemovalSelectionTest(unittest.TestCase):
    def test_score_budget_can_remove_fewer_than_fixed_ratio(self):
        scores = [
            BIResult(layer_idx=i, mean_bi=score, std_bi=0.0, n_samples=1)
            for i, score in enumerate([0.9, 0.9, 0.10, 0.11, 0.50, 0.51, 0.9, 0.9])
        ]

        removed = select_layers_to_remove(
            scores,
            ratio=0.50,
            bi_score_ratio=0.10,
            protect_edges=2,
        )

        self.assertEqual(removed, [2, 3])

    def test_edge_layers_are_protected(self):
        scores = [
            BIResult(layer_idx=i, mean_bi=0.01 if i in {0, 7} else 0.5, std_bi=0.0, n_samples=1)
            for i in range(8)
        ]

        removed = select_layers_to_remove(scores, ratio=0.25, protect_edges=2)

        self.assertNotIn(0, removed)
        self.assertNotIn(7, removed)


class HeadPruningSelectionTest(unittest.TestCase):
    def test_importance_budget_can_prune_fewer_than_fixed_ratio(self):
        scores = [
            HeadScore(layer=0, kv_group=0, importance=0.10, n_q_heads_in_group=2),
            HeadScore(layer=0, kv_group=1, importance=0.11, n_q_heads_in_group=2),
            HeadScore(layer=1, kv_group=0, importance=0.90, n_q_heads_in_group=2),
            HeadScore(layer=1, kv_group=1, importance=0.91, n_q_heads_in_group=2),
        ]
        layer_dims = [(4, 2, 16), (4, 2, 16)]

        pruned = select_heads_to_prune(
            scores,
            layer_dims,
            ratio=0.50,
            importance_score_ratio=0.05,
        )

        self.assertEqual(pruned, {0: {0}})

    def test_per_layer_floor_keeps_half_kv_groups(self):
        scores = [
            HeadScore(layer=0, kv_group=0, importance=0.10, n_q_heads_in_group=2),
            HeadScore(layer=0, kv_group=1, importance=0.11, n_q_heads_in_group=2),
            HeadScore(layer=1, kv_group=0, importance=0.90, n_q_heads_in_group=2),
            HeadScore(layer=1, kv_group=1, importance=0.91, n_q_heads_in_group=2),
        ]
        layer_dims = [(4, 2, 16), (4, 2, 16)]

        pruned = select_heads_to_prune(scores, layer_dims, ratio=0.75)

        self.assertEqual(pruned, {0: {0}, 1: {0}})


if __name__ == "__main__":
    unittest.main()
