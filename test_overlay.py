"""CPU tests for the public CLI and optical solver."""
import json
import unittest

import numpy as np
from overlay import base
import basis


class OverlayTest(unittest.TestCase):
    def test_integrity(self):
        basis.verify()
        for split in ("held", "shift"):
            with np.load(basis.A / (split + "_bank.npz"), allow_pickle=False) as z:
                self.assertEqual(set(z.files), {"X", "seeds"})
                self.assertEqual(z["X"].shape, (512, 32, 2))

    def test_controls(self):
        for bad in [{"calibrate": True, "noise": "ideal"}, {"design": "gp", "params": {"pitch": 6}},
                    {"index": -1}, {"dose": 0}, {"dx": 24, "dy": 24}]:
            with self.assertRaises(ValueError):
                basis.options(bad)

    def test_demo(self):
        config = json.loads((base / "examples/demo.json").read_text(encoding="utf-8-sig"))
        m, a = basis.simulate(config, lambda _: None)
        queries = m["search"]["queries"]
        self.assertEqual(len(set(q["id"] for q in queries)), 20)
        self.assertEqual(a["counts"].shape, (2, 11, 72, 72))
        self.assertEqual(a["contrasts"].shape, (2, 3, 72, 72))
        self.assertEqual(a["null"].shape, (39, 2))
        for key in ("counts", "reference", "contrasts", "gain"):
            self.assertTrue(np.isfinite(a[key]).all())
        np.testing.assert_allclose(a["contrasts"][:, 0], a["counts"].sum(1) / a["air"].sum(1), rtol=2e-5)
        self.assertAlmostEqual(m["threshold"], float(np.sort(np.linalg.norm(a["null"], axis=1))[-2]), places=4)
        self.assertTrue(all(q["weak"] > 0 for q in queries))


if __name__ == "__main__":
    unittest.main()
