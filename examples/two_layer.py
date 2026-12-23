"""Run from the checkout with python -m examples.two_layer."""

from __future__ import annotations

from elisa_learn import TwoLayerGLE


def main() -> None:
    network = TwoLayerGLE(batch=2, inputs=2, hidden=3, outputs=1,
                          hidden_weights=[[1, 0], [0, 1], [0.5, -0.5]],
                          output_weights=[[0.5, -1, 0.25]])
    network.advance([[1, 2], [-1, 1]], [[0.5], [-0.25]], steps=4,
                    dt=0.25, tau_m=2, tau_r=1, eta=0.125)
    print(network.output.rates_view.tolist())


if __name__ == "__main__":
    main()
