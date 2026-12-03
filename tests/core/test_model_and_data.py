from types import SimpleNamespace
import unittest

import torch

from dataset.lm_dataset import (
    collate_lm_batch,
    reservoir_sample_lm_batches,
)
from dataset.sft_dataset import encode_sft_example
from model.model_miniscale import MiniScaleConfig, MiniScaleForCausalLM
from model.tokenizer import load_tokenizer


class ModelAndDataTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        self.tokenizer = load_tokenizer()
        self.config = MiniScaleConfig.smoke()
        self.model = MiniScaleForCausalLM(self.config)

    def test_tokenizer_round_trip(self) -> None:
        text = "MiniScale 你好"
        self.assertEqual(self.tokenizer.decode(self.tokenizer.encode(text)), text)

    def test_forward_and_backward(self) -> None:
        ids = torch.randint(4, self.config.vocab_size, (2, 12))
        output = self.model(ids, labels=ids)
        self.assertEqual(output.logits.shape, (2, 12, self.config.vocab_size))
        self.assertTrue(torch.isfinite(output.loss))
        output.loss.backward()
        self.assertIsNotNone(self.model.embedding.weight.grad)

    def test_kv_cache_matches_full_context_and_sliding_generation(self) -> None:
        self.config.max_position_embeddings = 8
        self.model.eval()
        ids = torch.randint(4, self.config.vocab_size, (2, 7))
        with torch.no_grad():
            prefill = self.model(ids[:, :4], use_cache=True)
            continued = self.model(ids[:, 4:], past_key_values=prefill.past_key_values)
            torch.testing.assert_close(continued.logits, self.model(ids).logits[:, 4:])
        self.assertEqual(prefill.past_key_values[0][0].shape, (2, 2, 4, 8))
        options = dict(max_new_tokens=5, temperature=0, eos_token_id=-1)
        torch.testing.assert_close(
            self.model.generate(ids, **options, use_cache=True),
            self.model.generate(ids, **options),
        )

    def test_no_repeat_ngram_blocks_completion_loops(self) -> None:
        def repeated_forward(input_ids: torch.Tensor, **_kwargs: object) -> object:
            logits = torch.zeros(
                (*input_ids.shape, self.config.vocab_size), dtype=torch.float32
            )
            logits[:, -1, 5] = 10
            return SimpleNamespace(logits=logits)

        self.model.forward = repeated_forward  # type: ignore[method-assign]
        prompt = torch.tensor([[10, 11]])
        generated = self.model.generate(
            prompt,
            max_new_tokens=3,
            temperature=0,
            no_repeat_ngram_size=1,
            eos_token_id=259,
        )
        completion = generated[0, prompt.shape[1] :].tolist()
        self.assertEqual(len(completion), len(set(completion)))
        self.assertEqual(completion[0], 5)

    def test_sampling_with_a_private_generator_is_reproducible(self) -> None:
        prompt = torch.tensor([[10, 11]])
        first = self.model.generate(
            prompt,
            max_new_tokens=4,
            temperature=0.7,
            top_p=0.9,
            generator=torch.Generator().manual_seed(123),
            eos_token_id=259,
        )
        second = self.model.generate(
            prompt,
            max_new_tokens=4,
            temperature=0.7,
            top_p=0.9,
            generator=torch.Generator().manual_seed(123),
            eos_token_id=259,
        )
        self.assertTrue(torch.equal(first, second))

    def test_tied_embedding_is_initialized_once_with_zero_padding_row(self) -> None:
        self.assertIs(self.model.lm_head.weight, self.model.embedding.weight)
        self.assertEqual(int(torch.count_nonzero(self.model.embedding.weight[self.config.pad_token_id])), 0)

    def test_residual_projection_initialization_is_depth_scaled(self) -> None:
        torch.manual_seed(7)
        config = MiniScaleConfig(
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
        model = MiniScaleForCausalLM(config)
        expected = 0.02 / (2 * config.num_hidden_layers) ** 0.5
        self.assertAlmostEqual(
            float(model.layers[0].attention.output.weight.detach().std()), expected, delta=0.001
        )
        self.assertAlmostEqual(float(model.layers[0].mlp.down.weight.detach().std()), expected, delta=0.001)
        self.assertAlmostEqual(
            float(model.layers[0].attention.query.weight.detach().std()), 0.02, delta=0.001
        )

    def test_causality(self) -> None:
        self.model.eval()
        first = torch.tensor([[1, 10, 11, 12, 13]])
        second = torch.tensor([[1, 10, 11, 99, 98]])
        with torch.no_grad():
            first_logits = self.model(first).logits[:, :3]
            second_logits = self.model(second).logits[:, :3]
            masked_logits = self.model(first, attention_mask=torch.ones_like(first)).logits[:, :3]
        torch.testing.assert_close(first_logits, second_logits)
        torch.testing.assert_close(first_logits, masked_logits)

    def test_sft_masks_non_assistant_tokens(self) -> None:
        _, labels = encode_sft_example(
            [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4"}],
            self.tokenizer,
        )
        self.assertIn(-100, labels)
        self.assertGreater(sum(label != -100 for label in labels), 0)

    def test_collate_pads_labels_with_ignore_index(self) -> None:
        batch = collate_lm_batch([
            {"input_ids": torch.tensor(ids), "labels": torch.tensor(ids)}
            for ids in ([1, 4, 2], [1, 2])
        ])
        self.assertEqual(batch["input_ids"].tolist(), [[1, 4, 2], [1, 2, 0]])
        self.assertEqual(batch["labels"].tolist(), [[1, 4, 2], [1, 2, -100]])
        self.assertEqual(batch["attention_mask"].tolist(), [[1, 1, 1], [1, 1, 0]])

    def test_validation_reservoir_is_deterministic_and_spans_stream(self) -> None:
        examples = [
            {
                "input_ids": torch.tensor([index, index + 1]),
                "labels": torch.tensor([index, index + 1]),
            }
            for index in range(100)
        ]

        def selected() -> list[int]:
            batches = reservoir_sample_lm_batches(
                examples,
                batch_size=2,
                batches=2,
                pad_token_id=0,
                seed=17,
            )
            return [int(value) for batch in batches for value in batch["input_ids"][:, 0]]

        self.assertEqual(selected(), selected())
        self.assertTrue(any(index >= 4 for index in selected()))


if __name__ == "__main__":
    unittest.main()
