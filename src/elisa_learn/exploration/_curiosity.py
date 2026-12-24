"""Rewards an agent gives itself."""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING, Any, Final

from .._callers import Closed, ShownDict
from .._handles import Handle, done
from .._library_calls import lend, quick
from ._progress import LearningProgress, SharedProgress

if TYPE_CHECKING:
    from collections.abc import Hashable, Sequence

    from typing_extensions import Buffer, Self

    from .._types import FilePath

_NOTHING: Final = array("d")
# How failures are followed: the rates of the quick and the slow average, and the confidence.
_FAILURES: Final = 0.1, 0.01, 2.5


def _seen(value: float | None) -> array[float]:
    return _NOTHING if value is None else array("d", (value,))


def _stream(values: Sequence[float] | Buffer, output: memoryview[Any]) -> array[float] | memoryview[Any]:
    """A stream of doubles as the library reads it, which is never the memory it writes."""
    try:
        view = memoryview(values)  # type: ignore[arg-type]  # what is no buffer is converted
    except TypeError:
        return array("d", values)  # type: ignore[arg-type]  # it holds numbers
    if view.obj is output.obj:
        raise ValueError("the rewards cannot take the place of what was observed")
    return view if view.format == "d" and view.c_contiguous and view.ndim == 1 else array("d", view)


class IntrinsicReward(Closed):
    """What exploring was worth, apart from any reward of the task's.

    The keywords weigh its sources; a source without a weight is off.

    - learning: how fast predictions in this context are getting better.
    - competence: how fast success in it is becoming more common.
    - information: how much less undecided a belief became.
    - novelty: how seldom the context was visited.
    - controllability: how much better an outcome is predicted by knowing the
      action taken.
    - transfer: how fast other contexts improve while this one is practised.

    reward() returns their weighted sum, `latest` holds each source's share
    of it, and `totals` each one's sum so far. Feed it to a learner as a
    stream of its own, with a critic of its own:

        ActorCritic(..., critics={"curiosity": Critic(0.9, weight=0.5, stream="curiosity")})
        learner.report_reward(reward, next_inputs, streams={"curiosity": curious.reward(room, error=error)})
    """

    progress = SharedProgress()
    SOURCES = ("learning", "competence", "information", "novelty", "controllability", "transfer")

    def __init__(self, *, progress: LearningProgress | None = None, **weights: float) -> None:
        self._check(weights)
        self.progress = LearningProgress() if progress is None else progress
        self._handle = Handle("curious", *lend(array("d", (weights.get(name, 0.0) for name in self.SOURCES))),
                              *lend(array("d", _FAILURES)))
        self._one = array("d", (0.0,))

    @classmethod
    def load(cls, path: FilePath, *, progress: LearningProgress) -> Self:
        """The rewards that a file holds. `progress`, which has a file of its own, is the record they learned from."""
        curious = cls.__new__(cls)
        curious._handle, curious.progress, curious._one = Handle.load("curious", path), progress, array("d", (0.0,))
        return curious

    def save(self, path: FilePath) -> None:
        """Keep the rewards in a file, for load(). Save `progress` too."""
        self._handle.save(path)

    def _check(self, weights: dict[str, float]) -> None:
        if not weights or not weights.keys() <= {*self.SOURCES}:
            raise ValueError(f"weigh some of the sources {', '.join(self.SOURCES)}")

    def weigh(self, **weights: float) -> None:
        """Change how much the named sources count from now on, such as novelty=0.0 to turn one off."""
        self._check(weights)
        done(quick("curious_weigh")(self._handle.number, *lend(array("d", ({**self.weights, **weights}).values()))))

    def _parts(self, number: int, instead: str) -> dict[str, float]:
        size = len(self.SOURCES)
        found = array("d", bytes(8 * 3 * size))
        done(quick("curious_parts")(self._handle.number, *lend(found)))
        return ShownDict(zip(self.SOURCES, found[number * size:]), instead)

    @property
    def weights(self) -> dict[str, float]:
        """How much each source counts."""
        return self._parts(2, "call weigh(), as in weigh(novelty=0.0)")

    @property
    def latest(self) -> dict[str, float]:
        """What each source gave last."""
        return self._parts(0, "keep a dict of your own")

    @property
    def totals(self) -> dict[str, float]:
        """What each source gave in all."""
        return self._parts(1, "keep a dict of your own, and take the difference")

    def reward(self, context: Hashable = None, *, error: float | None = None, success: float | None = None,
               entropy: tuple[float, float] | None = None, blind_error: float | None = None) -> float:
        """The reward for what was just done in `context`.

        error is how wrong its prediction was, success from zero to one how
        well what was tried went, entropy a pair of how undecided a belief was
        before and after, and blind_error how wrong the prediction was that
        did not know the action, which needs the error beside it.
        """
        before, after = (None, None) if entropy is None else entropy
        self._run(context, _seen(error), _seen(success), _seen(before), _seen(after), _seen(blind_error), self._one)
        return self._one[0]

    def reward_into(self, output: Buffer, context: Hashable = None, *, errors: Sequence[float] = (),
                    successes: Sequence[float] = (), entropy: tuple[Sequence[float], Sequence[float]] | None = None,
                    blind_errors: Sequence[float] = ()) -> None:
        """Write one intrinsic reward per observation in a single context into a double buffer.

        Supply a double buffer per observed stream and a pair of buffers for
        entropy before and after. Leave absent streams empty.
        """
        rewards = memoryview(output)
        if rewards.format != "d" or rewards.readonly or not rewards.c_contiguous or rewards.ndim != 1:
            raise ValueError("provide a writable contiguous double buffer")
        streams = errors, successes, *(((), ()) if entropy is None else entropy), blind_errors
        self._run(context, *(_stream(values, rewards) for values in streams), rewards)

    def _run(self, context: Hashable, *streams: array[float] | memoryview[Any]) -> None:
        """Let the library reward steps. The last stream receives the rewards."""
        progress = self.progress
        lent = [part for stream in streams for part in lend(stream)]
        if progress.told("curious_reward", self._handle.number, progress._handle.number, progress._context(context), *lent[:-2], out=tuple(lent[-2:])):
            raise ValueError("provide one value per step in each intrinsic reward stream, and errors beside blind errors")
