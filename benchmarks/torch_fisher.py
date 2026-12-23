"""The library's empirical-Fisher step written in PyTorch, as an optimizer, so that the race can time one algorithm
in both.

It takes the step of `optimizer="empirical_fisher"` with the trust region
off, as src/elisa_learn/_gpu_training/_curvature.py writes it
on the host. Each layer's gradient G is its weights' gradient with the
bias's as one more column. Every `fold_every` updates, from the first on, G
folds into running means of G Gᵀ and Gᵀ G, each decaying by `decay` and
corrected for its start as Adam's moments are. After the first fold and
after every `invert_every`th fold from it, each layer's damped factors
L + d s/n I and R + d s/m I are inverted through their Cholesky
decompositions, s being the factors' common trace, d the damping, and n
and m the factors' rows. Each update's step is s (L + d s/n I)⁻¹ G
(R + d s/m I)⁻¹, scaled down to a root mean square of `bound` where it is
larger, and the parameters move by the learning rate times it.

With `half_products`, the folds' and the steps' products read
half-precision operands and sum in single precision, as the library's do
on a GPU with half-precision products: each operand is first multiplied by
a power of two that brings its largest magnitude between 2¹⁴ and 2¹⁵, and
the product is divided by both powers. An inversion's inverses are
narrowed once, for every step until the next inversion. The inversion
itself stays in single precision.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from collections.abc import Iterable

# The power of two an operand's largest magnitude is brought to, or just above, before it is narrowed to half
# precision: below the largest finite half, with room for rounding.
_NARROWED_EXPONENT = 14


def narrowed(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`matrix` in half precision, multiplied by a power of two that brings its largest magnitude between 2¹⁴ and
    2¹⁵, and the inverse of that power, which undoes it."""
    largest = matrix.abs().amax().clamp_min(torch.finfo(torch.float32).tiny)
    power = torch.exp2(_NARROWED_EXPONENT - torch.floor(torch.log2(largest)))
    # A logarithm rounded up across a power of two leaves the largest magnitude at 2¹⁵, which halving brings back.
    power = torch.where(largest * power >= 2.0 ** (_NARROWED_EXPONENT + 1), power / 2, power)
    return (matrix * power).half(), 1.0 / power


def product(left: tuple[torch.Tensor, torch.Tensor], right: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """`left @ right` in single precision, from two operands `narrowed` left."""
    (left_values, left_inverse), (right_values, right_inverse) = left, right
    return torch.mm(left_values, right_values, out_dtype=torch.float32) * (left_inverse * right_inverse)


class EmpiricalFisher(torch.optim.Optimizer):
    """The library's empirical-Fisher step for a stack of dense layers, each a group of its weights and bias."""

    def __init__(self, layers: Iterable[tuple[torch.Tensor, torch.Tensor]], *, lr: float = 1.0, damping: float = 0.1,
                 decay: float = 0.95, fold_every: int = 4, invert_every: int = 1, bound: float | None = None,
                 gradient_scale: float = 1.0, half_products: bool = False) -> None:
        """`layers` holds each layer's weights, outputs by inputs, and bias, in pairs. Each gradient is multiplied
        by `gradient_scale` before it is used, so that the gradient of a mean loss steps as that of the sum the
        library takes."""
        super().__init__([{"params": [weights, bias]} for weights, bias in layers], {"lr": lr})
        self.damping, self.decay, self.bound = damping, decay, bound
        self.fold_every, self.invert_every = fold_every, invert_every
        self.gradient_scale, self.half_products = gradient_scale, half_products
        self.updates, self.folds = 0, 0

    @torch.no_grad()
    def step(self, closure: None = None) -> None:
        folding = self.updates % self.fold_every == 0
        self.folds += int(folding)
        inverting = folding and (self.folds - 1) % self.invert_every == 0
        for group in self.param_groups:
            weights, bias = group["params"]
            gradient = torch.cat([weights.grad, bias.grad[:, None]], dim=1).float() * self.gradient_scale
            state = self.state[weights]
            if folding:
                self._fold(state, gradient)
            if inverting:
                self._invert(state)
            step = self._bounded(state["scale"] * self._step_products(state, gradient))
            weights.add_(step[:, :-1], alpha=-group["lr"])
            bias.add_(step[:, -1], alpha=-group["lr"])
        self.updates += 1

    def _fold(self, state: dict[str, Any], gradient: torch.Tensor) -> None:
        """Folds one gradient into the layer's running means of G Gᵀ and Gᵀ G."""
        if self.half_products:
            halves = narrowed(gradient)
            transposed = (halves[0].t(), halves[1])
            left, right = product(halves, transposed), product(transposed, halves)
        else:
            left, right = gradient @ gradient.t(), gradient.t() @ gradient
        if "left" not in state:
            state["left"], state["right"] = torch.zeros_like(left), torch.zeros_like(right)
        state["left"].mul_(self.decay).add_(left, alpha=1 - self.decay)
        state["right"].mul_(self.decay).add_(right, alpha=1 - self.decay)

    def _invert(self, state: dict[str, Any]) -> None:
        """Inverts the layer's damped factors, corrected for the means' start, and keeps their common trace."""
        correction = 1 - self.decay ** self.folds
        left, right = state["left"] / correction, state["right"] / correction
        scale = torch.trace(left)
        inverses = [torch.cholesky_inverse(torch.linalg.cholesky_ex(
            factor + (self.damping * scale / len(factor)) * torch.eye(len(factor), device=factor.device)).L)
            for factor in (left, right)]
        state["scale"] = scale
        state["inverses"] = [narrowed(inverse) for inverse in inverses] if self.half_products else inverses

    def _step_products(self, state: dict[str, Any], gradient: torch.Tensor) -> torch.Tensor:
        """(L + d s/n I)⁻¹ G (R + d s/m I)⁻¹, from the inverses the last inversion kept."""
        left, right = state["inverses"]
        if self.half_products:
            return product(narrowed(product(left, narrowed(gradient))), right)
        return left @ gradient @ right

    def _bounded(self, step: torch.Tensor) -> torch.Tensor:
        """The step scaled down to a root mean square of the bound, where it is larger."""
        if self.bound is None:
            return step
        size = step.square().mean().sqrt()
        return step * torch.clamp(self.bound / size.clamp_min(torch.finfo(torch.float32).tiny), max=1.0)
