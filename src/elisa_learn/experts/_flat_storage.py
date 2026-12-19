"""Pack dense expert parameters into owned, disjoint optimizer columns."""

from array import array
from itertools import chain


def pack_route_parameters(layers, records, router_records, router_models, moments):
    # Moving an aliased parameter into a private slab would silently break the
    # alias. Check the same state and model buffers the native call will see.
    moving = [record[name] for record in records for name in ("weights", "bias", *moments)]
    owners = {id(value.obj if type(value) is memoryview else value) for value in moving}
    expert_views = {id(value) for record in records for value in record.values() if type(value) is memoryview}
    seen = set()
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

    parameters, velocity, second = array("f"), array("f"), array("f")
    weights, biases, scales = array("I"), array("I"), array("f")
    for record in records:
        parameters.extend(record["weights"])
        parameters.extend(record["bias"])
        if "velocity" in moments:
            velocity.extend(record["velocity"])
        if "second_moment" in moments:
            second.extend(record["second_moment"])
        weights.append(len(record["weights"]))
        biases.append(len(record["bias"]))
        scales.append(record["eta_scale"])

    parameter_view, velocity_view, second_view = map(memoryview, (parameters, velocity, second))
    offset, replacements = 0, []
    for layer, weight_count, bias_count in zip(layers, weights, biases, strict=True):
        split = offset + weight_count
        end = split + bias_count
        views = {"weights": parameter_view[offset:split], "bias": parameter_view[split:end]}
        if velocity:
            views["velocity"] = velocity_view[offset:end]
        if second:
            views["second_moment"] = second_view[offset:end]
        replacements.append((layer, views))
        offset = end

    for layer, views in replacements:
        layer._install_packed_views(views)
    return {"parameters": parameters, "velocity": velocity, "second_moment": second,
            "weights": weights, "biases": biases, "scales": scales}
