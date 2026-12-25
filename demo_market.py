"""Generate a small, self-contained Qlib daily provider for the training example."""

import numpy as np
import pandas as pd


def write_market(root):
    # One year for validation, one for window extensions and reward calculation.
    dates = pd.bdate_range("2000-01-03", periods=504).strftime("%Y-%m-%d")
    rng = np.random.default_rng(42)
    (root / "calendars").mkdir(parents=True)
    (root / "instruments").mkdir()
    (root / "calendars/day.txt").write_text("\n".join(dates) + "\n", encoding="utf-8")
    with (root / "instruments/all.txt").open("w", encoding="utf-8") as instruments:
        for i in range(200):
            name = f"DEMO{i:04d}"
            instruments.write(f"{name}\t{dates[0]}\t{dates[-1]}\n")
            directory = root / "features" / name.lower()
            directory.mkdir(parents=True)
            close = 100 * np.cumprod(1 + rng.normal(0, 0.012, len(dates)))
            opening = close * (1 + rng.normal(0, 0.005, len(dates)))
            high = np.maximum(opening, close) * (1 + rng.uniform(0, 0.01, len(dates)))
            low = np.minimum(opening, close) * (1 - rng.uniform(0, 0.01, len(dates)))
            fields = {
                "open": opening, "high": high, "low": low, "close": close,
                "vwap": (opening + high + low + close) / 4,
                "volume": rng.lognormal(10, 0.5, len(dates)),
            }
            for key, values in fields.items():
                # Qlib stores the first calendar offset followed by little-endian float32s.
                np.r_[0, values].astype("<f4").tofile(directory / f"{key}.day.bin")
