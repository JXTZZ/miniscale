from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from model.model_miniscale import MiniScaleConfig, MiniScaleForCausalLM
from model.tokenizer import load_tokenizer
from trainer.checkpoint import read_checkpoint
from trainer.runtime.tracking import WandbTracker
from trainer.train_pretrain import PretrainOptions, run_pretrain_jsonl


class FakeRun:
    id = "run-123"

    def __init__(self) -> None:
        self.logged: list[tuple[dict[str, object], int | None]] = []
        self.summary: dict[str, object] = {}
        self.exit_code: int | None = None

    def log(self, values: dict[str, object], *, step: int | None = None) -> None:
        self.logged.append((values, step))

    def finish(self, *, exit_code: int) -> None:
        self.exit_code = exit_code


class FailingRun(FakeRun):
    def __init__(self) -> None:
        super().__init__()
        self.log_calls = 0

    def log(self, values: dict[str, object], *, step: int | None = None) -> None:
        self.log_calls += 1
        raise ConnectionError("temporary W&B outage")


class FakeWandb:
    def __init__(self, outcomes: list[object] | None = None) -> None:
        self.outcomes = list(outcomes or [])
        self.init_calls: list[dict[str, object]] = []

    def init(self, **kwargs: object) -> object:
        self.init_calls.append(kwargs)
        if not self.outcomes:
            return FakeRun()
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    @staticmethod
    def Table(*, columns: list[str], data: list[list[object]]) -> dict[str, object]:
        return {"columns": columns, "data": data}


def metric(step: int) -> dict[str, object]:
    return {
        "step": step,
        "tokens_seen": step * 10,
        "train_loss": 2.0,
        "learning_rate": 1e-4,
        "grad_norm": 0.5,
    }


class TrackingTests(unittest.TestCase):
    def test_initialization_failure_queues_and_retries(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            recovered_run = FakeRun()
            wandb = FakeWandb([ConnectionError("service unavailable"), recovered_run])
            with (
                patch.dict("sys.modules", {"wandb": wandb}),
                self.assertWarnsRegex(RuntimeWarning, "retry at step 2"),
            ):
                tracker = WandbTracker.start(
                    enabled=True,
                    project="MiniScale",
                    entity=None,
                    name=None,
                    run_id="stable-id",
                    mode="online",
                    config={},
                    directory=directory,
                    retry_every_steps=2,
                )
            self.assertIsNotNone(tracker)
            assert tracker is not None
            self.assertEqual(tracker.run_id, "stable-id")
            tracker.log(metric(1))
            self.assertTrue((Path(directory) / "wandb_pending.jsonl").exists())
            tracker.log(metric(2))
            self.assertEqual([step for _, step in recovered_run.logged], [1, 2])
            self.assertFalse((Path(directory) / "wandb_pending.jsonl").exists())

    def test_disabled_tracker_does_not_import_wandb(self) -> None:
        tracker = WandbTracker.start(
            enabled=False,
            project="MiniScale",
            entity=None,
            name=None,
            run_id=None,
            mode="disabled",
            config={},
            directory=".",
        )
        self.assertIsNone(tracker)

    def test_metrics_and_generations_upload_separately(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            generation = Path(directory) / "generation.json"
            generation.write_text(json.dumps({
                "step": 10,
                "samples": [{
                    "language": "zh",
                    "name": "chinese",
                    "prompt": "你好",
                    "response": "世界",
                    "generated_tokens": 2,
                }],
            }), encoding="utf-8")
            run = FakeRun()
            tracker = WandbTracker(
                FakeWandb(), run,
                pending_path=Path(directory) / "pending.jsonl",
            )
            value = metric(10)
            value.update({
                "validation_loss": 2.1,
                "perplexity": 8.17,
                "best_val_loss": 2.1,
                "target_tokens_seen": 90,
                "examples_seen": 12,
                "tokens_per_second": 1234.0,
                "supervised_tokens_per_second": 432.0,
                "update_seconds": 0.25,
                "validation_token_accuracy": 0.25,
                "validation_target_tokens": 80,
            })
            tracker.log(value, generation_path=generation)

            scalar_values, scalar_step = run.logged[0]
            table_values, table_step = run.logged[1]
            self.assertEqual(scalar_step, 10)
            self.assertEqual(scalar_values["train/loss"], 2.0)
            self.assertEqual(scalar_values["eval/loss"], 2.1)
            self.assertEqual(scalar_values["train/target_tokens_seen"], 90)
            self.assertEqual(scalar_values["train/examples_seen"], 12)
            self.assertEqual(scalar_values["performance/tokens_per_second"], 1234.0)
            self.assertEqual(scalar_values["eval/token_accuracy"], 0.25)
            self.assertNotIn("eval/generations", scalar_values)
            self.assertIsNone(table_step)
            self.assertIn("eval/generations", table_values)

    def test_logging_failure_is_non_fatal_then_backfills(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            failed_run = FailingRun()
            recovered_run = FakeRun()
            wandb = FakeWandb([recovered_run])
            tracker = WandbTracker(
                wandb,
                failed_run,
                init_kwargs={"id": "run-123", "resume": "allow"},
                pending_path=Path(directory) / "pending.jsonl",
                retry_every_steps=2,
            )
            with self.assertWarnsRegex(RuntimeWarning, "retried at step 12"):
                tracker.log(metric(10))
            tracker.log(metric(11))
            self.assertEqual(len(wandb.init_calls), 0)
            tracker.log(metric(12))

            self.assertEqual(failed_run.log_calls, 1)
            self.assertEqual([step for _, step in recovered_run.logged], [10, 11, 12])
            self.assertFalse((Path(directory) / "pending.jsonl").exists())

    def test_dpo_metrics_and_comparison_generations(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            generation = Path(directory) / "dpo-generation.json"
            generation.write_text(json.dumps({
                "stage": "dpo",
                "step": 5,
                "samples": [{
                    "language": "zh",
                    "name": "comparison",
                    "prompt": "你好",
                    "policy_response": "新回答",
                    "reference_response": "旧回答",
                    "policy_generated_tokens": 3,
                    "reference_generated_tokens": 3,
                }],
            }), encoding="utf-8")
            run = FakeRun()
            tracker = WandbTracker(FakeWandb(), run)
            value = metric(5)
            value.update({
                "pairs_seen": 16,
                "preference_accuracy": 0.75,
                "reward_margin": 0.2,
                "validation_loss": 0.6,
                "validation_reward_accuracy": 0.8,
                "validation_reward_margin": 0.3,
                "validation_pairs": 10,
                "best_val_loss": 0.6,
            })
            tracker.log(value, generation_path=generation)
            scalars, _ = run.logged[0]
            table, _ = run.logged[1]
            self.assertEqual(scalars["train/pairs_seen"], 16)
            self.assertEqual(scalars["eval/reward_accuracy"], 0.8)
            self.assertIn("reference_response", table["eval/generations"]["columns"])

    def test_pending_queue_survives_process_restart(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            pending = Path(directory) / "wandb_pending.jsonl"
            first = WandbTracker(
                FakeWandb(),
                FailingRun(),
                pending_path=pending,
                retry_every_steps=100,
            )
            with self.assertWarns(RuntimeWarning):
                first.log(metric(5))
            self.assertTrue(pending.exists())

            recovered_run = FakeRun()
            wandb = FakeWandb([recovered_run])
            with patch.dict("sys.modules", {"wandb": wandb}):
                second = WandbTracker.start(
                    enabled=True,
                    project="MiniScale",
                    entity=None,
                    name=None,
                    run_id="run-123",
                    mode="online",
                    config={},
                    directory=directory,
                    initial_step=5,
                )
            self.assertIsNotNone(second)
            self.assertEqual([step for _, step in recovered_run.logged], [5])
            self.assertFalse(pending.exists())

    def test_training_resume_reattaches_run_and_uploads_pending_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.jsonl"
            corpus.write_text(
                json.dumps({"text": "Training metrics survive outages. " * 4}) + "\n",
                encoding="utf-8",
            )
            output = root / "run"
            pending = output / "wandb_pending.jsonl"
            options = PretrainOptions(
                steps=2,
                sequence_length=16,
                gradient_accumulation_steps=1,
                warmup_steps=0,
                validation_fraction=0,
                generation_every=0,
                save_every=0,
                device="cpu",
                wandb_enabled=True,
                wandb_retry_every_steps=10,
            )
            tokenizer = load_tokenizer()
            model = MiniScaleForCausalLM(MiniScaleConfig.smoke())
            original_forward = model.forward
            batches = 0

            def interrupt_second_batch(*args: object, **kwargs: object):
                nonlocal batches
                batches += 1
                if batches == 2:
                    raise KeyboardInterrupt
                return original_forward(*args, **kwargs)

            recovered = FakeRun()
            wandb = FakeWandb([FailingRun(), ConnectionError("still offline"), recovered])
            # Keep PyTorch's lazy imports when restoring this one module.
            if "wandb" in sys.modules:
                self.addCleanup(sys.modules.__setitem__, "wandb", sys.modules["wandb"])
            else:
                self.addCleanup(sys.modules.pop, "wandb", None)
            sys.modules["wandb"] = wandb
            with (
                patch.object(model, "forward", side_effect=interrupt_second_batch),
                self.assertWarnsRegex(RuntimeWarning, "W&B upload failed"),
                self.assertRaises(KeyboardInterrupt),
            ):
                run_pretrain_jsonl(
                    model, tokenizer, corpus, output, replace(options, wandb_run_id="run-123")
                )

            checkpoint = output / "checkpoints/emergency_step_00000001.pt"
            self.assertEqual(read_checkpoint(checkpoint)["training_state"]["wandb_run_id"], "run-123")
            self.assertTrue(pending.is_file())
            with pending.open("a", encoding="utf-8") as queue:
                queue.write(json.dumps({"kind": "metric", "metric": metric(5)}) + "\n")
                queue.write(json.dumps({"kind": "generation", "step": 5, "path": "stale.json"}) + "\n")

            result = run_pretrain_jsonl(
                MiniScaleForCausalLM(MiniScaleConfig.smoke()),
                tokenizer,
                corpus,
                output,
                replace(options, resume_from=checkpoint),
            )

            self.assertEqual(wandb.init_calls[-1]["id"], "run-123")
            self.assertEqual(result["wandb_run_id"], "run-123")
            self.assertEqual([step for _, step in recovered.logged], [1, 2])
            self.assertFalse(pending.exists())

    def test_resume_without_tracking_trims_pending_queue(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            queue = Path(directory) / "wandb_pending.jsonl"
            retained = {"kind": "metric", "metric": metric(2)}
            stale = {"kind": "generation", "step": 3, "path": "stale.json"}
            queue.write_text("".join(json.dumps(record) + "\n" for record in (retained, stale)))
            tracker = WandbTracker.start(
                enabled=False, project="MiniScale", entity=None, name=None, run_id=None,
                mode="disabled", config={}, directory=directory, initial_step=2,
            )
            self.assertIsNone(tracker)
            self.assertEqual([json.loads(line) for line in queue.read_text().splitlines()], [retained])


if __name__ == "__main__":
    unittest.main()
