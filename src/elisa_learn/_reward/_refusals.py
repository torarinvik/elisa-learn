"""What Python raises where the library refuses a call on an actor."""

from __future__ import annotations

from typing import Final

_NONFINITE, UNSTARTED, DIVERGED, EARLY = 2, 30, 31, 33
# What a call that comes out of turn is told.
_TURNS: Final = {"choose": "report the previous action's reward before selecting another action",
                 "reward": "select an action before reporting its reward", "watch": "only a resting learner watches",
                 "rest": "report the previous action's reward before resting"}


def refusal(status: int, call: str = "") -> Exception:
    """What an actor raises where the library refuses to `choose`, `reward`, `learn`, `watch` or `rest`."""
    if call == "choose" and status == UNSTARTED:
        return ValueError("inputs are required for the first action of an episode")
    if status in (UNSTARTED, EARLY):
        return RuntimeError(_TURNS.get(call, "the call comes out of turn"))
    if call == "reward":
        return ValueError("reward must be finite" if status == _NONFINITE else
                          "state and observation buffers must match layer dimensions and give a defined TD error")
    if status == DIVERGED:
        return FloatingPointError("the actor could not form finite action probabilities")
    return ValueError("the learner must keep the shape it had when learning began" if call == "learn" else
                      "state and observation buffers must match layer dimensions")
