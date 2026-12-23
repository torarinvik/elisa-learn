"""Run with python -m examples.multilayer after building the extension."""

from __future__ import annotations

from collections.abc import Sequence
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from elisa_learn import DenseGLE, MultilayerGLE


def main(widths: Sequence[int] = (2, 3, 1, 2), steps: int = 12) -> None:
    if len(widths) < 2 or min(widths) < 1 or steps < 2:
        raise ValueError("provide at least two positive widths and at least two training steps")
    batch = 2
    network = MultilayerGLE(
        DenseGLE(batch, source, target,
                 [0.125 if i % (source + 1) == 0 else 0.0625 for i in range(source * target)])
        for source, target in zip(widths, widths[1:])
    )
    inputs = [[[0.25 * ((step + sample + feature) % 5) for feature in range(widths[0])]
               for sample in range(batch)] for step in range(steps)]
    signals = [[[0.125 * ((step + 2 * sample + feature) % 3 - 1) for feature in range(widths[-1])]
                for sample in range(batch)] for step in range(steps)]
    split = steps // 2
    network.run(inputs[:split], signals[:split], dt=.25, tau_m=2., tau_r=1., eta=.0625)
    with TemporaryDirectory() as folder:
        checkpoint = Path(folder) / "checkpoint.json"
        checkpoint.write_text(json.dumps(network.state_dict(), allow_nan=False), encoding="utf-8")
        resumed = MultilayerGLE.from_state_dict(json.loads(checkpoint.read_text(encoding="utf-8")))
    trajectory = resumed.run(inputs[split:], signals[split:], record_layer=0,
                             dt=.25, tau_m=2., tau_r=1., eta=.0625)
    print(f"Recorded layer 0 rates with shape {trajectory.shape}")
    print(f"Final output rates {resumed.layers[-1].rates_view.tolist()}")


if __name__ == "__main__":
    main()
