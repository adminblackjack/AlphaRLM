import json
import os
import shlex
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import pandas as pd
import pyarrow.parquet as pq
import yaml

from qlib.data.data import ExpressionD
from qlib.data.dataset.handler import DataHandlerLP
from qlib.utils import init_instance_by_config

from prepare import QLIB_RULES, build_prompt, prepare
from reward import _init_market, compute_score, factor_frame, passes_fcv, tmb

ROOT = Path(__file__).resolve().parent


class ExampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name) / "example run"
        prepare(cls.root)
        cls.provider = str(cls.root / "demo_market")

    def test_records(self):
        train = pq.read_table(self.root / "train.parquet").to_pylist()
        valid = pq.read_table(self.root / "valid.parquet").to_pylist()
        self.assertEqual((len(train), len(valid)), (20, 4))
        self.assertEqual(train[0]["prompt"][0]["role"], "user")
        self.assertIn(QLIB_RULES, train[0]["prompt"][0]["content"])
        self.assertEqual(train[0]["reward_model"], {"ground_truth": ""})
        self.assertEqual(len({row["extra_info"]["index"] for row in train + valid}), 24)

    def test_paper_prompt(self):
        prompt = build_prompt("A {title}", "An abstract.")
        self.assertTrue(prompt.startswith("You are an expert in the financial domain"))
        self.assertIn("uniqueness and informational advantage", prompt)
        self.assertIn("Available operators and factor format: " + QLIB_RULES, prompt)
        self.assertIn("Paper title and abstract: A {title}; An abstract.", prompt)
        self.assertLess(prompt.index(QLIB_RULES), prompt.index("Paper title and abstract:"))
        self.assertIn("provide factor expressions using field = factor_expression.", prompt)
        self.assertTrue(prompt.endswith("mathematical superscripts or subscripts."))

    def test_custom_input_and_no_overwrite(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "sample.jsonl"
            with source.open("w", encoding="utf-8") as stream:
                for i in range(10):
                    paper = {"title": f"Example {i}", "abstract": "Volume changes",
                             "unused": "exclude this"}
                    print(json.dumps(paper), file=stream)
            prepare(root, source)
            row = pq.read_table(root / "train.parquet").to_pylist()[0]
            self.assertIn("Example 0", row["prompt"][0]["content"])
            self.assertIn("Volume changes", row["prompt"][0]["content"])
            self.assertNotIn("exclude this", str(row))
            with self.assertRaises(FileExistsError):
                prepare(root, source)

    def test_output_guard(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            prepare(ROOT)

    def test_launcher(self):
        with TemporaryDirectory() as tmp:
            run_dir = self.root
            env = {"PATH": os.environ["PATH"], "RUN_DIR": str(run_dir), "DRY_RUN": "1"}
            for mode in [[], ["--smoke"]]:
                with self.subTest(mode=mode):
                    cmd = ["bash", str(ROOT / "run_dapo_8B.sh"), *mode]
                    output = subprocess.check_output(cmd, cwd=tmp, env=env, text=True)
                    args = shlex.split(output)
                    self.assertEqual(args[:3], ["python3", "-m", "recipe.dapo.main_dapo"])
                    options = dict(arg.split("=", 1) for arg in args[3:])
                    self.assertEqual(options["trainer.n_gpus_per_node"], "4")
                    self.assertEqual(options["actor_rollout_ref.actor.ppo_mini_batch_size"], "4")
                    self.assertEqual(options["actor_rollout_ref.actor.ulysses_sequence_parallel_size"], "2")
                    self.assertEqual(options["data.train_files"], f"'{run_dir}/train.parquet'")
                    self.assertEqual(options["reward.custom_reward_function.name"], "compute_score")
                    self.assertEqual(options["+reward.custom_reward_function.reward_kwargs.provider_uri"],
                                     f"'{self.provider}'")
                    self.assertEqual(options["actor_rollout_ref.rollout.name"], "sglang")
                    self.assertEqual(options["data.max_response_length"], "8192")
                    self.assertEqual(options["reward.reward_kwargs.overlong_buffer_cfg.len"], "1024")
                    if mode:
                        self.assertEqual(options["trainer.total_training_steps"], "1")
                        self.assertEqual(options["trainer.save_freq"], "-1")
                    else:
                        self.assertNotIn("trainer.total_training_steps", options)

    def test_reward_configs(self):
        _, start, end = _init_market(self.provider)
        fields = ["Mean($close, 5)", "$volume"]
        expected = factor_frame(fields[0], start, end)
        for market in ("csi300", "sp500"):
            with self.subTest(market=market):
                path = ROOT / "config" / f"qlib_config_reward_{market}.yaml"
                dataset = yaml.safe_load(path.read_text(encoding="utf-8"))["task"]["dataset"]
                params = dataset["kwargs"]["handler"]["kwargs"]
                self.assertEqual(params["instruments"], market)
                params.update(instruments="all", fields=fields, start_time=start, end_time=end,
                              fit_start_time=start, fit_end_time=end)
                dataset["kwargs"]["segments"]["insample"] = [start, end]
                frame = init_instance_by_config(dataset).prepare(
                    "insample", col_set=["feature", "label"], data_key=DataHandlerLP.DK_I
                )
                self.assertEqual(list(frame["feature"]), ["alpha0", "alpha1"])
                pd.testing.assert_frame_equal(frame[expected.columns], expected)

    def test_fcv_rejects_month_only_leakage(self):
        def load(symbol, start, end, freq):
            values = pd.Series(1.0, index=range(start, end + 1))
            if end == 251 + 21:
                values.iloc[0] = 2.0
            return values

        expr = Mock()
        expr.get_extended_window_size.return_value = (0, 0)
        expr.load.side_effect = load
        self.assertFalse(passes_fcv(expr, "DEMO0000"))

    def test_score(self):
        text = 'field = Ref($close,-1)\n```python\nfield = "Corr(Delta(Log($close),5),$vwap,20)"\n```'
        result = compute_score(solution_str=text, provider_uri=self.provider)
        self.assertEqual(result["fcv_reward"], 1)
        self.assertGreater(result["tmb_reward"], 0)
        self.assertEqual(result["score"], 1 + 4 * result["tmb_reward"])

    def test_valid_but_flat(self):
        result = compute_score(solution_str="field = $close/$close", provider_uri=self.provider)
        self.assertEqual(result, {"score": 1, "fcv_reward": 1, "tmb_reward": 0})

    def test_invalid(self):
        for expr in ["Ref($close,-1)", "unknown($close)", "Delta($high,-1)",
                     "Ref(Ref($close,-1),3)", "Mean($close,", ""]:
            with self.subTest(expr=expr):
                result = compute_score(solution_str="field = " + expr, provider_uri=self.provider)
                self.assertEqual(result["score"], 0)

    def test_qlib_expressions(self):
        symbol, _, _ = _init_market(self.provider)
        for field in ["Mean($volume, 0)", "Mean($close, 300)",
                      "Skew($close, 10)", "Kurt($close, 10)",
                      "If($close > EMA($open, 20), 1, -1)",
                      "Rsquare($high, 20) - Slope($low, 10)",
                      "WMA(Abs(Resi($close, 20)), 5) / Quantile($volume, 30, 0.5)"]:
            with self.subTest(field=field):
                self.assertTrue(passes_fcv(ExpressionD.get_expression_instance(field), symbol))

    def test_group_means_without_cap(self):
        frame = pd.DataFrame({
            ("feature", "alpha0"): [1, 2, 3, 3, 2, 1],
            ("label", "LABEL0"): [0, .02, .01, .01, .01, 0],
        }, index=pd.MultiIndex.from_product([[0, 1], list("abc")], names=["datetime", "instrument"]))
        self.assertAlmostEqual(tmb(frame, groups=3), 1.5)
        self.assertAlmostEqual(tmb(10 * frame, groups=3), 15)


if __name__ == "__main__":
    unittest.main()
