"""Pack dense expert parameters into owned, disjoint optimizer columns."""

from __future__ import annotations

from array import array
from itertools import chain
from typing import TYPE_CHECKING

from .._layers import _cpu_backend

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .._layers import DenseGLE
    from .._types import LayerModel, LayerRecord, LentRecord


def pack_route_parameters(layers: Sequence[DenseGLE], records: list[LayerRecord], router_records: list[LayerRecord],
                          router_models: list[LayerModel], moments: tuple[str, ...]) -> LentRecord:
    # Moving an aliased parameter into a private slab would silently break the
    # alias. Check the same state and model buffers the native call will see.
    moving = [record[name] for record in records for name in ("weights", "bias", *moments)]
    owners = {id(value.obj if type(value) is memoryview else value) for value in moving}
    expert_views = {id(value) for record in records for value in record.values() if type(value) is memoryview}
    seen: set[int] = set()
    for record in chain(records, router_records, router_models):
        for value in record.values():
            if type(value) in (array, memoryview) and value:
                identity = id(value)
                overlaps = (
                    type(value) is memoryview and identity not in expert_views and id(value.obj) in owners
                )
                if identity in seen or overlaps:
                    raise ValueError("flat routes require independent expert and router buffers")
                seen.add(identity)

    backend = _cpu_backend()
    storage = backend.pack_route_parameters(records, "velocity" in moments, "second_moment" in moments)
    parameter_view = backend.route_parameters(storage)
    velocity_view = backend.route_velocity(storage)
    second_view = backend.route_second_moment(storage)
    weights = backend.route_weights(storage)
    biases = backend.route_biases(storage)
    scales = backend.route_scales(storage)
    offset, replacements = 0, []
    for layer, weight_count, bias_count in zip(layers, weights, biases):
        split = offset + weight_count
        end = split + bias_count
        views = {"weights": parameter_view[offset:split], "bias": parameter_view[split:end]}
        if velocity_view:
            views["velocity"] = velocity_view[offset:end]
        if second_view:
            views["second_moment"] = second_view[offset:end]
        replacements.append((layer, views))
        offset = end

    for layer, views in replacements:
        layer._install_packed_views(views)
    return {"parameters": parameter_view, "velocity": velocity_view, "second_moment": second_view,
            "weights": weights, "biases": biases, "scales": scales}
