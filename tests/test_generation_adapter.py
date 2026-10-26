"""No weights/GPU required: test EOS, padding, truncation and decoding settings."""
from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from src.sampling import TransformersBackend


class FakeTensor:
    def __init__(self, rows):
        self.rows = rows
        self.shape = (len(rows), len(rows[0]))

    def __getitem__(self, index):
        rows, columns = index
        return FakeTensor([row[columns] for row in self.rows[rows]])

    def tolist(self):
        return self.rows


class FakeBatch(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["continue_final_message"]
        return "fixed prompt"

    def __call__(self, prompt, **kwargs):
        assert kwargs["add_special_tokens"] is False
        return FakeBatch(input_ids=FakeTensor([[5, 6, 7]]))

    def decode(self, tokens, **kwargs):
        return " ".join(str(t) for t in tokens if t not in (0, 2, 3))


class GenerationAdapterTests(unittest.TestCase):
    def test_eos_is_distinguished_from_length_limit_with_padded_batch(self):
        calls, seeds = {}, []
        def generate(**kwargs):
            calls.update(kwargs)
            return FakeTensor([[5, 6, 7, 10, 2, 0, 0], [5, 6, 7, 11, 12, 13, 14]])
        backend = TransformersBackend.__new__(TransformersBackend)
        backend.torch = SimpleNamespace(manual_seed=seeds.append,
            cuda=SimpleNamespace(manual_seed_all=lambda seed: None), inference_mode=nullcontext)
        backend.tokenizer = FakeTokenizer()
        backend.model = SimpleNamespace(device="cuda", generation_config=SimpleNamespace(eos_token_id=[2, 3]), generate=generate)
        backend.decoding = {"temperature": .7, "top_p": .9, "max_new_tokens": 4}
        answers = backend.generate({"nums": [1, 2, 3, 4], "target": 24}, 2, 123)
        self.assertEqual(answers[0], {"text": "10", "generated_tokens": 2, "finish_reason": "eos"})
        self.assertEqual(answers[1]["finish_reason"], "length")
        self.assertEqual(answers[1]["generated_tokens"], 4)
        self.assertEqual(calls["num_return_sequences"], 2)
        self.assertEqual(calls["top_k"], 0)
        self.assertTrue(calls["do_sample"])
        self.assertEqual(seeds, [123])


if __name__ == "__main__":
    unittest.main()
