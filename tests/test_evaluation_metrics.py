import unittest

from src.evaluation import aggregate_mean_metrics, scope_metrics


class EvaluationMetricTests(unittest.TestCase):
    def test_scope_metric_uses_k_neutral_hit_name(self):
        trace = {
            "trace_id": "trace-1",
            "subset": "hand_crafted",
            "gold_step": 7,
        }
        scope_row = {
            "trace_id": "trace-1",
            "method": "random_scope",
            "selected_steps": [3, 7, 10],
            "scope_tokens": 0,
        }

        row = scope_metrics(trace, scope_row)
        aggregated = aggregate_mean_metrics([row])

        self.assertEqual(row["hit_at_k"], 1)
        self.assertNotIn("hit_at_3", row)
        self.assertEqual(aggregated[0]["mean_hit_at_k"], 1.0)
        self.assertNotIn("mean_hit_at_3", aggregated[0])


if __name__ == "__main__":
    unittest.main()
