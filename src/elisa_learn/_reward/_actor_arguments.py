"""What a caller hands an actor-critic, checked and packed for the library."""

from __future__ import annotations

from array import array
from collections.abc import Callable, Iterable
from math import isfinite
from operator import index
from typing import TYPE_CHECKING

from .._network import MultilayerGLE

if TYPE_CHECKING:
    from typing import SupportsIndex

    from typing_extensions import TypeGuard

    Scored = Callable[[tuple[float, ...], tuple[int, ...]], Iterable[Iterable[float]]]


def lends_layers(model: object) -> TypeGuard[MultilayerGLE]:
    """Whether the library may run the network itself, instead of a method that it has of its own or on a GPU."""
    return (type(model) is MultilayerGLE and model.device == "cpu"
            and "run" not in vars(model) and "reset_state" not in vars(model))


def scoring(model: MultilayerGLE, actions: int, features: Scored | SupportsIndex | None,
            width: SupportsIndex | None) -> tuple[int | None, Scored | None, int]:
    """The layer or the function that shows features of each action, if any does, and how many."""
    if features is None:
        if width is not None:
            raise ValueError("action_feature_width requires action_features")
        return None, None, 0
    if callable(features):
        if width is None or index(width) < 1:
            raise ValueError("a callable action_features requires positive action_feature_width")
        return None, features, index(width)
    layer, count = index(features), len(model._layers)
    if model.device != "cpu" or not -count <= layer < count:
        raise ValueError("an action feature layer must select a layer of a CPU network")
    shown, remainder = divmod(model._layers[layer].outputs, actions)
    if shown < 1 or remainder or (width is not None and index(width) != shown):
        raise ValueError("the action feature layer must emit one equal-width vector per action")
    return layer % count, None, shown


def available_among(actions: int, chosen: Iterable[SupportsIndex]) -> array[int]:
    """The actions that may be taken now, of so many."""
    available = tuple(map(index, chosen))
    if (not available or len(set(available)) != len(available)
            or min(available) < 0 or max(available) >= actions):
        raise ValueError("available_actions must contain distinct valid action indices")
    return array("I", available)


def feature_rows(rows: Iterable[Iterable[float]], count: int, width: int, refusal: str) -> array[float]:
    """Rows of features for `count` actions as one buffer."""
    packed = [array("d", row) for row in rows]
    if len(packed) != count or any(len(row) != width or not all(map(isfinite, row)) for row in packed):
        raise ValueError(refusal)
    return array("d", b"".join(packed))
