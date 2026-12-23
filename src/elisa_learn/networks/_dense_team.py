"""Dense networks of any shapes that a mixture of experts teaches together."""

from __future__ import annotations

from array import array
from ctypes import c_uint64
from typing import TYPE_CHECKING, overload

from .. import _library_binding

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from .._types import Borrowed
    from ._dense_network import DenseNetwork


class DenseTeam:
    """The experts of a `MixtureLearner` where they differ in depth or width, side by side in the team's own arrays.

    The networks move in, and stay the same objects: read, write, run and
    save each as before. Let the team have them before a learner of another
    kind does, since what that borrowed stays behind.
    """

    def __init__(self, networks: Iterable[DenseNetwork]) -> None:
        self.networks: tuple[DenseNetwork, ...] = tuple(networks)
        if not self.networks or len(set(map(id, self.networks))) != len(self.networks):
            raise ValueError("a team needs networks, each of them once")
        self._counts = array("Q", (count for network in self.networks for count in network._counts))
        self._cells = array("f", bytes(4 * sum(len(network._cells) for network in self.networks)))
        counts, cells = memoryview(self._counts), memoryview(self._cells)
        for network in self.networks:
            described, held = len(network._counts), len(network._cells)
            cells[:held] = memoryview(network._cells)
            network._keep_in(counts[:described], cells[:held])  # type: ignore[arg-type]  # its cells are FP32
            counts, cells = counts[described:], cells[held:]

    def __len__(self) -> int:
        return len(self.networks)

    def __iter__(self) -> Iterator[DenseNetwork]:
        return iter(self.networks)

    @overload
    def __getitem__(self, place: int) -> DenseNetwork: ...
    @overload
    def __getitem__(self, place: slice) -> tuple[DenseNetwork, ...]: ...
    def __getitem__(self, place: int | slice) -> DenseNetwork | tuple[DenseNetwork, ...]:
        return self.networks[place]

    def part(self, network: int, layer: int, name: str) -> memoryview[float]:
        """The live float32 values of a layer's part in one network, as `DenseNetwork.part` gives them."""
        return self.networks[network].part(layer, name)

    def _lent_counts(self) -> tuple[Borrowed, int]:
        return _library_binding.lent(self._counts, c_uint64, "Q")

    @property
    def _outputs(self) -> int:
        return self.networks[0].widths[-1]

    def _like(self, members: Iterable[int], moments: int) -> DenseTeam:
        """Networks at rest with the shapes of these members, whose weights are zero until the library fills them in."""
        networks = [self.networks[member] for member in members]
        return DenseTeam(type(one)._described(1, one.batch, one.widths, one.activations, [()] * len(one.activations), moments)
                         for one in networks)
