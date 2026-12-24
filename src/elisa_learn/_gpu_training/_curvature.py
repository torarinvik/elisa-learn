"""What a program sees of the curvature that divides a network's gradients.

A probe is a block's exact reverse run on random unit output errors in
place of the real ones. Its gradient G for a layer, with the biases as one
more input, satisfies E[vec(G) vec(G)^T] = J^T J, the Gauss-Newton matrix
of the block's outputs in that layer's parameters. The library keeps
running means of G G^T and G^T G for each network, and its step for a layer is
s (L + d s/n I)^-1 G (R + d s/m I)^-1, with s the factors' common trace and
d the damping.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, NamedTuple, NoReturn

if TYPE_CHECKING:
    from array import array
    from collections.abc import Sequence

    from .._types import Widths

INSTEAD: Final = ("a network keeps the damping, decay, floor, bound and blocks that its first train_blocks() with a curvature was "
                  "given, and a copy() of it takes others")


class Curvature(NamedTuple):
    """One network's Kronecker-factored matrix for each layer, copied out of the library.

    `shapes` has each layer's outputs and inputs, `factors` every layer's two factors one after another, `damping` is relative
    to the mean curvature, and `probes` counts the gradients that the factors have taken in.
    """

    shapes: Sequence[Widths]
    factors: array[float]
    damping: float
    probes: int

    def __setattr__(self, name: str, value: object) -> NoReturn:
        raise AttributeError(f"Curvature.{name} cannot be set, since this is a copy: {INSTEAD}")

    @property
    def left(self) -> list[memoryview[float]]:
        """Each layer's factor over its neurons."""
        return self._matrices()[::2]

    @property
    def right(self) -> list[memoryview[float]]:
        """Each layer's factor over its inputs and the bias."""
        return self._matrices()[1::2]

    def _matrices(self) -> list[memoryview[float]]:
        found, first = [], 0
        for size in _sizes(self.shapes):
            found.append(memoryview(self.factors).toreadonly()[first:first + size * size].cast("B").cast("d", (size, size)))
            first += size * size
        return found


def factor_values(shapes: Sequence[Widths]) -> int:
    """How many numbers the factors of such layers take."""
    return sum(size * size for size in _sizes(shapes))


def _sizes(shapes: Sequence[Widths]) -> list[int]:
    """The rows of every layer's two factors."""
    return [size for outputs, inputs in shapes for size in (outputs, inputs + 1)]
