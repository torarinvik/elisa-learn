"""Starting weights for a layer drawn from a seeded generator."""
from math import sqrt
from operator import index
from random import Random

from ._data._library_samples import call, generator_state, zeros

# How each scheme scales its draws from the layer's widths.
_SCHEMES = ("glorot", "he", "uniform")


def initial_weights(rows, columns, *, scheme, scale, seed):
    """A rows-by-columns matrix of starting weights as one FP32 array per row.

    "glorot" draws uniformly within sqrt(6 / (rows + columns)), which keeps
    a tanh or logistic layer's rates in their sensitive range. "he" draws
    from a normal distribution with deviation sqrt(2 / columns), suited to
    rectifiers. "uniform" draws within plus or minus scale. scale, when
    given, multiplies the glorot and he draws too. The same seed gives the
    same weights on every machine.
    """
    if scheme not in _SCHEMES:
        raise ValueError(f"unknown initialization {scheme!r}; choose one of {', '.join(_SCHEMES)}")
    rows, columns = index(rows), index(columns)
    if min(rows, columns) < 1:
        raise ValueError("layer dimensions must be positive")
    if scheme == "uniform" and scale is None:
        raise ValueError("uniform initialization needs a scale")
    factor = 1.0 if scale is None else float(scale)
    if not factor > 0:
        raise ValueError("scale must be positive")
    weights = zeros("f", rows * columns)
    if scheme == "he":
        call("draw_normals", generator_state(seed), factor * sqrt(2.0 / columns), weights)
    else:
        call("draw_uniforms", generator_state(seed), factor if scheme == "uniform" else factor * sqrt(6.0 / (rows + columns)),
             weights)
    return [weights[first:first + columns] for first in range(0, len(weights), columns)]


class InitializedLayer:
    """Adds `DenseGLE.initialized`, which draws the layer's starting weights."""

    @classmethod
    def initialized(cls, batch, inputs, outputs, *, initialization="glorot", scale=None, seed=None,
                    backward_initialization=None, **options):
        """A layer whose weights are drawn by `initialization` from `seed`.

        initialization is "glorot", "he" or "uniform" (which needs scale).
        backward_initialization, when given, draws backward weights the
        same way, which turns on learned feedback. Every other keyword
        reaches the constructor unchanged.
        """
        generator = Random(seed)
        weights = initial_weights(outputs, inputs, scheme=initialization, scale=scale,
                                  seed=generator.getrandbits(64))
        if backward_initialization is not None:
            if "backward_weights" in options:
                raise ValueError("pass backward_weights or backward_initialization, not both")
            options["backward_weights"] = initial_weights(inputs, outputs, scheme=backward_initialization,
                                                          scale=scale, seed=generator.getrandbits(64))
        return cls(batch, inputs, outputs, weights, **options)
