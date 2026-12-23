import unittest

import numpy as np

from src.data import make_task
from src.lora import LoRALinear, accuracy, cross_entropy


class TestLoRA(unittest.TestCase):
    def setUp(self):
        self.task = make_task(n_train=1500, n_test=400)
        self.model = LoRALinear(self.task["w0"], rank=4, alpha=8.0)

    def test_adapter_starts_as_noop(self):
        # B is zero-initialised, so delta must be exactly zero.
        self.assertTrue(np.allclose(self.model.delta(), 0.0))
        x = self.task["x_test"]
        self.assertTrue(np.allclose(self.model.forward(x),
                                    x @ self.task["w0"].T))

    def test_parameter_counts(self):
        d_out, d_in = self.task["w0"].shape
        self.assertEqual(self.model.trainable_parameters(), 4 * (d_in + d_out))
        self.assertLess(self.model.trainable_parameters(), d_in * d_out)

    def test_gradients_match_finite_differences(self):
        rng = np.random.default_rng(0)
        self.model.B = rng.normal(0, 0.1, size=self.model.B.shape)
        x, y = self.task["x_train"][:32], self.task["y_train"][:32]
        _loss, grad_a, grad_b = self.model.loss_and_gradients(x, y)
        eps = 1e-6
        for param, grad in ((self.model.A, grad_a), (self.model.B, grad_b)):
            i, j = 0, 0
            original = param[i, j]
            param[i, j] = original + eps
            plus = cross_entropy(self.model.forward(x), y)
            param[i, j] = original - eps
            minus = cross_entropy(self.model.forward(x), y)
            param[i, j] = original
            self.assertAlmostEqual((plus - minus) / (2 * eps), grad[i, j],
                                   places=4)

    def test_training_improves_and_base_stays_frozen(self):
        w0_before = self.model.w0.copy()
        x, y = self.task["x_test"], self.task["y_test"]
        before = accuracy(self.model.forward(x), y)
        self.model.fit(self.task["x_train"], self.task["y_train"],
                       epochs=25, lr=0.05)
        after = accuracy(self.model.forward(x), y)
        self.assertGreater(after, before)
        self.assertTrue(np.array_equal(self.model.w0, w0_before))

    def test_merge_equivalence(self):
        self.model.fit(self.task["x_train"], self.task["y_train"],
                       epochs=5, lr=0.05)
        error = self.model.merge_equivalence_error(self.task["x_test"])
        self.assertLess(error, 1e-10)



class TestSecurityBounds(unittest.TestCase):
    def test_peft_example_requires_pinned_revision(self):
        import inspect
        from src.hf_peft_example import build_peft_model
        param = inspect.signature(build_peft_model).parameters["revision"]
        self.assertIs(param.default, inspect.Parameter.empty)
        with self.assertRaises(TypeError):
            build_peft_model("gpt2")  # type: ignore[call-arg]
        with self.assertRaises(ValueError):
            build_peft_model("gpt2", revision="")

    def test_peft_example_disables_remote_code(self):
        from pathlib import Path
        source = Path("src/hf_peft_example.py").read_text()
        self.assertIn("trust_remote_code=False", source)
        self.assertIn("revision=revision", source)

if __name__ == "__main__":
    unittest.main()
