"""Small, deterministic tests. No competition files or saved predictions are required."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd

from model import BASE_RULE, FAMILY_PORT, ID, training_pairs, vote_basis, vote_stack
from predict import RULE, check_output, run


class SharedWeightsTest(unittest.TestCase):
    def test_components(self):
        names = (BASE_RULE,) + sum(FAMILY_PORT, ())
        self.assertEqual(len(set(names)), 31)
        self.assertEqual(tuple(map(len, FAMILY_PORT)), (5, 2, 5, 18))
        self.assertEqual(RULE, 'vote31_shared')

    def test_comparisons(self):
        # An event comes before censoring at the same time. Pairs cannot cross folds.
        a, b = training_pairs(np.array([2, 2, 4, 9]), np.array([1, 0, 1, 0]), np.array([0, 0, 0, 1]))
        self.assertEqual(set(zip(a.tolist(), b.tolist())), {(0, 1), (0, 2)})

    def test_direction(self):
        x = np.random.default_rng(42).standard_normal((7, 31))
        args = ((5, 2, 5, 18), np.ones(30, dtype=bool), "scales")
        v = vote_basis(x, *args)
        self.assertEqual(v.shape, (7, 60))
        np.testing.assert_allclose(v, -vote_basis(-x, *args))

    def test_shared_fit(self):
        rng = np.random.default_rng(12)
        names = (BASE_RULE,) + sum(FAMILY_PORT, ())
        n = 120
        t = rng.uniform(1, 100, n)
        f = np.arange(n) % 4
        e = (rng.uniform(size=n) < .7).astype(float)
        z = {name: -t / 30 + rng.normal(size=n) for name in names}
        q = {name: rng.normal(size=8) for name in names}
        p, w = vote_stack(t, e, f, z, q, False, check=True)
        for width in ("tight_", "broad_"):
            values = [w["scales"]["weights"][width + name] for name in FAMILY_PORT[2]]
            np.testing.assert_allclose(values, values[0], rtol=0, atol=1e-14)
        self.assertTrue(np.isfinite(p['scales']).all())

    def test_output_contract(self):
        good = pd.DataFrame({ID: ["alpha", "beta"], "prediction": [.2, -.1]})
        check_output(good, good)
        for bad in (good.iloc[::-1].reset_index(drop=True), good.assign(prediction=np.nan),
                    good.assign(**{ID: ["alpha", "alpha"]}), good.drop(columns=ID)):
            with self.assertRaises(ValueError):
                check_output(bad, good)

    def test_existing_file_is_safe(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "existing.csv"
            target.write_text("unchanged")
            with self.assertRaises(FileExistsError):
                run(Path(folder), target)
            self.assertEqual(target.read_text(), "unchanged")


if __name__ == "__main__":
    unittest.main()
