"""Build verl chat records from fictional examples or local JSONL."""

import argparse
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from demo_market import write_market


QLIB_RULES = Path(__file__).with_name("qlib_rules.md").read_text(encoding="utf-8").rstrip()


def examples():
    topics = [
        ("Price persistence", "closing prices"),
        ("Trading activity", "volume"),
        ("Short-term reversal", "recent price changes"),
        ("Liquidity shocks", "changes in trading activity"),
    ]
    for topic, variable in topics:
        for days in (2, 3, 5, 10, 15, 20):
            yield {
                "title": f"{topic} over {days} sessions",
                "abstract": f"We ask whether unusual {variable} over the past "
                            f"{days} sessions predict next-day returns.",
            }


def build_prompt(title, abstract):
    """Build a prompt adapted from the paper's Alpha mining prompt."""
    return f"""You are an expert in the financial domain, and your task is to uncover technical alpha factors.
You can draw inspiration from the title and abstract of a paper.
Write a financial technical alpha factor.
The factor should have uniqueness and informational advantage, and should not overlap too much with common simple alphas.

Available operators and factor format: {QLIB_RULES}

Paper title and abstract: {title}; {abstract}

First output your reasoning.
In the final result, provide factor expressions using field = factor_expression.
Only use the provided operators and market variables.
Time-series operations must use the provided functions and must not be expressed with mathematical superscripts or subscripts."""


def record(paper, index):
    if not isinstance(paper, dict):
        raise ValueError(f"Expected a JSON object in record {index}")
    for key in ("title", "abstract"):
        if not isinstance(paper.get(key), str) or not paper[key].strip():
            raise ValueError(f"Missing {key} in record {index}")
    prompt = build_prompt(paper["title"].strip(), paper["abstract"].strip())
    return {
        "data_source": "factor_example",
        "prompt": [{"role": "user", "content": prompt}],
        "reward_model": {"ground_truth": ""},
        "extra_info": {"index": index},
    }


def prepare(output, source=None):
    if output.resolve().is_relative_to(Path(__file__).resolve().parent):
        raise ValueError("Choose an output directory outside the example repository.")
    for name in ("train.parquet", "valid.parquet", "demo_market"):
        if (output / name).exists():
            raise FileExistsError(f"Refusing to overwrite {output / name}")
    if source is None:
        papers = list(examples())
    else:
        with source.open(encoding="utf-8") as stream:
            papers = []
            for line_no, line in enumerate(stream, 1):
                if line.strip():
                    try:
                        papers.append(json.loads(line))
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"Invalid JSON on line {line_no}") from exc
    if len(papers) < 2:
        raise ValueError("Supply at least two records for training and validation.")
    rows = [record(paper, i) for i, paper in enumerate(papers)]
    split = len(rows) - max(1, len(rows) // 5)
    output.mkdir(parents=True, exist_ok=True)
    write_market(output / "demo_market")
    for name, part in (("train", rows[:split]), ("valid", rows[split:])):
        path = output / f"{name}.parquet"
        with path.open("xb") as stream:
            pq.write_table(pa.Table.from_pylist(part), stream)
        print(f"{path}: {len(part)} prompts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="JSONL containing title and abstract")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.output, args.input)
