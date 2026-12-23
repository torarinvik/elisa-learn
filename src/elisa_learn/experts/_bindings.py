"""What an expert network's native calls borrow from the networks of its experts, and when to look at them again."""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING, TypedDict, overload

from .._credit._buffers import zeros
from .._layers import _latest_change
from ._routes import refresh_route_binding, restore_cleared_moments

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from typing import Literal

    from .._credit._row_trainer import RowTrainer
    from .._network import MultilayerGLE, PendingBindings
    from .._types import Floats, LayerModel, LayerRecord, Lent
    from ._network import ExpertNetwork
    from ._route_schedule import _ExpertBindingRevision
    from ._routes import RouteBinding, RouteUpdate


class TeamLayout(TypedDict):
    """How many layers each expert has, where its rows start, and how many threads there are."""
    depths: Lent
    starts: Lent
    threads: int


class BoundExperts:
    """The part of an ExpertNetwork that keeps its experts' layers ready for the library.

    The records, the models and the gradients of all dense experts lie one expert after another. A change to a few
    networks replaces their parts alone, as long as these keep their shape.
    """

    experts: list[RowTrainer | ExpertNetwork]
    router: RowTrainer
    _networks: dict[int, MultilayerGLE]
    _ran: Sequence[int]
    _starts: array[int]
    _empty_depths: array[int]
    # The change after which the networks were last looked at.
    _bound_at: int | None
    # Each expert's records and models, and the place of its first layer.
    _parts: dict[int, tuple[list[LayerRecord], list[LayerModel] | None, int]]
    _offsets: array[int]
    _widths: array[int]
    _widest: int
    _records: list[LayerRecord]
    _models: list[LayerModel] | None
    _team: TeamLayout
    # The same of the experts that ran, in lists that are filled anew, and whether they are.
    _compact: tuple[list[LayerRecord], list[LayerModel], TeamLayout]
    _selected: tuple[list[LayerRecord], list[LayerModel], TeamLayout] | None
    _gradients: array[float] | None
    _route_binding: RouteBinding | None
    _moment_names: tuple[str, ...]
    _moment_buffers: list[Floats]
    # The last moment list found to hold only nonempty memoryviews. The list is
    # replaced, never edited, so its identity keeps the finding.
    _unclearable_moments: list[Floats] | None
    _expert_binding_revision: _ExpertBindingRevision | None

    @staticmethod
    def _expert_bindings(network: MultilayerGLE, defer_models: bool, moments: tuple[str, ...] = ()) -> PendingBindings:
        records, models = network._cpu_bindings(1.0, defer_models=defer_models, moments=moments)
        if not defer_models and not models:
            models = [layer._model(1.0) for layer in network._layers]
        return records, models

    def _expert_buffers(self, network: MultilayerGLE, defer_models: bool,
                        moments: tuple[str, ...] = ()) -> tuple[list[LayerRecord], list[LayerModel] | None, int, int]:
        records, models = self._expert_bindings(network, defer_models, moments)
        width = size = 0
        for layer in network._layers:
            width += layer.outputs
        for record in records:
            size += len(record["weights"]) + len(record["bias"])
        return records, models, width, size

    def _refresh_experts(self, change: int, moments: tuple[str, ...]) -> int:
        """Keep offsets and scratch storage only when edited experts still fit."""
        previous = self._bound_at
        assert previous is not None  # _bound has looked at the networks before
        depths = self._team["depths"]
        updates: list[RouteUpdate] = []
        for place, network in self._networks.items():
            for layer in network._layers:
                if layer._revision > previous:
                    if moments:
                        network._start_moments(moments)
                        # These allocations are included in the records below.
                        change = _latest_change[0]
                    records, models, width, size = self._expert_buffers(network, self._models is None)
                    if (width != self._widths[place] or len(records) != depths[place]
                            or size != self._offsets[place + 1] - self._offsets[place]):
                        # The full rebuild must also initialize later experts.
                        if moments:
                            for member in self._networks.values():
                                member._start_moments(moments)
                        return _latest_change[0]
                    _, _, start = self._parts[place]
                    updates.append((place, start, records, models))
                    break
        # Publish only after every changed network has validated.
        if updates:
            route_binding = refresh_route_binding(self, updates)
            records = self._records.copy()
            models = None if self._models is None else self._models.copy()
            buffers = self._moment_buffers
            for place, start, own, configuration in updates:
                if self._moment_names and any(
                    record[name] is not records[start + index][name]
                    for index, record in enumerate(own) for name in self._moment_names
                ):
                    # Copy once and replace only the edited experts' spans.
                    if buffers is self._moment_buffers:
                        buffers = buffers.copy()
                    stride = len(self._moment_names)
                    buffers[start * stride:(start + len(own)) * stride] = [
                        record[name] for record in own for name in self._moment_names
                    ]
                records[start:start + len(own)] = own
                if models is not None and configuration is not None:
                    models[start:start + len(own)] = configuration
                self._parts[place] = own, configuration, start
            self._records, self._models = records, models
            self._moment_buffers = buffers
            self._compact[0].clear()
            self._compact[1].clear()
            self._selected = None
            self._route_binding = route_binding
        self._bound_at = change
        return change

    @overload
    def _bound(self, moments: tuple[str, ...] = (), *,
               defer_models: Literal[False] = False) -> tuple[list[LayerRecord], list[LayerModel], TeamLayout]: ...
    @overload
    def _bound(self, moments: tuple[str, ...] = (), *,
               defer_models: bool) -> tuple[list[LayerRecord], list[LayerModel] | None, TeamLayout]: ...
    def _bound(self, moments: tuple[str, ...] = (), *,
               defer_models: bool = False) -> tuple[list[LayerRecord], list[LayerModel] | None, TeamLayout]:
        """Prepare optimizer buffers before collecting the native layer records."""
        # Replacing a buffer changes the layer revision. Clearing one in place
        # leaves the revision unchanged, so check the bound arrays as well.
        initialize = moments and self._moment_names != moments
        cold_moments = moments if initialize and self._bound_at is None else ()
        if initialize and not cold_moments:
            for network in self._networks.values():
                network._start_moments(moments)
        elif moments and self._moment_buffers is not self._unclearable_moments:
            if not all(self._moment_buffers):
                restore_cleared_moments(self, moments)
            elif all(type(buffer) is memoryview for buffer in self._moment_buffers):
                # A memoryview's length is fixed, so these buffers cannot be emptied in place.
                self._unclearable_moments = self._moment_buffers
        change = _latest_change[0]
        if self._bound_at is not None and self._bound_at != change:
            revision = self._expert_binding_revision
            if revision is not None and revision.mark <= self._bound_at:
                self._bound_at = change
            else:
                change = self._refresh_experts(change, () if initialize else moments)
        if self._bound_at != change:
            records: list[LayerRecord] = []
            models: list[LayerModel] | None = None if defer_models else []
            widths = array("I", [0]) * len(self.experts)
            self._selected = None
            depths = array("I", [0]) * len(self.experts)
            parts: dict[int, tuple[list[LayerRecord], list[LayerModel] | None, int]] = {}
            offsets = array("Q", [0])
            for place in range(len(self.experts)):
                network = self._networks.get(place)
                if network is None:
                    offsets.append(offsets[-1])
                    continue
                own, own_models, widths[place], size = self._expert_buffers(network, defer_models, cold_moments)
                parts[place] = own, own_models, len(records)
                records += own
                if models is not None and own_models is not None:
                    models += own_models
                depths[place] = len(own)
                offsets.append(offsets[-1] + size)
            size = offsets[-1]
            self._parts, self._offsets = parts, offsets
            if self._gradients is not None and len(self._gradients) != size:
                self._gradients = None
            self._records, self._models = records, models
            self._route_binding = None
            self._widths = widths
            self._widest = max(widths)
            self._team = {"depths": depths, "starts": self._starts, "threads": self.router._threads}
            self._compact = [], [], {**self._team, "depths": array("I", [0]) * len(depths)}
            self._moment_names, self._moment_buffers = (), []
            self._bound_at = _latest_change[0] if cold_moments else change
        if self._gradients is None:
            self._gradients = zeros(self._offsets[-1])
        if moments and self._moment_names != moments:
            self._moment_buffers = [record[name] for record in self._records for name in moments]
            self._moment_names = moments
        if self._models is None and not defer_models:
            # Upgrade an activation-only binding atomically after all models validate.
            parts, models = {}, []
            for place, network in self._networks.items():
                _, configuration = self._expert_bindings(network, defer_models=False)
                own, _, start = self._parts[place]
                parts[place] = own, configuration, start
                models.extend(configuration or ())
            self._parts, self._models = parts, models
        return self._records, self._models, self._team

    def _selected_bindings(self) -> tuple[list[LayerRecord], list[LayerModel], TeamLayout]:
        full = self._bound()
        if len(self._ran) == len(self.experts):
            return full
        if self._selected is None:
            records, models, team = self._compact
            self._pack_layers(self._ran, records, team, models)
            self._selected = self._compact
        return self._selected

    def _pack_layers(self, active: Iterable[int], records: list[LayerRecord], team: TeamLayout,
                     models: list[LayerModel] | None = None) -> None:
        records.clear()
        if models is not None:
            models.clear()
        depths = team["depths"]
        depths[:] = self._empty_depths
        for place in active:
            if place in self._parts:
                own, configurations, _ = self._parts[place]
                depths[place] = len(own)
                records.extend(own)
                if models is not None and configurations is not None:
                    models.extend(configurations)
