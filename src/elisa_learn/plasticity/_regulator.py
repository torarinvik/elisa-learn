"""How freely to learn, from how learning goes."""

from __future__ import annotations

from ..exploration._bandits import Decision, LinearBandit, Tuner
from ..exploration._progress import LearningProgress


class PlasticityRegulator:
    """Learn freely what is getting better, preserve what is known, and be wary of the rest.

    observe() takes the errors of a context, such as a task, and returns the
    share of a step to take there: all of it while errors fall or too little
    was seen to tell, `preserve` once they are as low as `low`, and `doubt`
    where they are higher but stay, as with noise or for want of capacity. The
    share goes a part `speed` of the way there each time.
    """

    def __init__(self, *, low, preserve=0.05, doubt=0.3, speed=0.2, progress=None):
        if not all(0.0 <= share <= 1.0 for share in (preserve, doubt)) or not 0.0 < speed <= 1.0:
            raise ValueError("preserve and doubt must be in [0, 1] and speed in (0, 1]")
        self.progress = LearningProgress() if progress is None else progress
        self._low, self._speed = low, speed
        self._targets = {"learn": 1.0, "preserve": preserve, "doubt": doubt}
        self._shares: dict = {}

    def observe(self, errors, key=None) -> float:
        """Take in errors made before learning from what they were made on, and return the share of a step to take."""
        self.progress.observe(errors, key)
        self._shares[key] = self.progress._regulated(key, self._low, self._targets["preserve"], self._targets["doubt"],
                                                     self._speed, self.share(key))
        return self._shares[key]

    def observe_into(self, errors, shares, key=None) -> None:
        """Record the learning share after each error in a contiguous double buffer."""
        if type(self.progress) is not LearningProgress or type(self) is not PlasticityRegulator:
            raise TypeError("native trajectories require the built-in regulator and LearningProgress")
        last = self.progress._regulate_into(errors, shares, key, self._low, self._targets["preserve"],
                                            self._targets["doubt"], self._speed, self.share(key))
        if last is not None:
            self._shares[key] = last

    def verdict(self, key=None) -> str:
        """ "learn", "preserve" or "doubt", as LearningProgress.verdict() says."""
        return self.progress.verdict(key, low=self._low)

    def share(self, key=None) -> float:
        """The share of a step to take in a context now."""
        return self._shares.get(key, 1.0)


class LearnedPlasticity:
    """Find out which share of a step to take, for each way that learning can go.

    choose() looks at a context's errors, progress and noise and picks one
    of `shares`. report() then says how well that turned out, by any score
    that does not depend on the share, such as how far errors fell on what
    is being learned less how far they rose on what was known.
    """

    def __init__(self, shares=(0.0, 0.1, 0.3, 1.0), *, progress=None, confidence=1.0, seed=0):
        self.progress = LearningProgress() if progress is None else progress
        self.tuner = Tuner({share: share for share in shares},
                           LinearBandit(len(shares), 4, confidence=confidence, noise=0.1, seed=seed))
        self._decision = None

    def decide(self, key=None, *, changed=False) -> Decision:
        """Return a share and its feedback destination for a delayed result."""
        error, noise = self.progress.error(key), self.progress.noise(key)
        scale = (error or 0.0) + noise or 1.0
        context = (1.0, (error or 0.0) / scale, self.progress.progress(key) / scale, float(changed))
        return self.tuner.decide(context)

    def choose(self, key=None, *, changed=False) -> float:
        """Choose a share for the next report, given the latest progress and any change."""
        self._decision = self.decide(key, changed=changed)
        return self._decision.settings

    def report(self, score: float) -> None:
        """Say how well the latest choice turned out."""
        if self._decision is None:
            raise RuntimeError("choose() before reporting a score")
        decision, self._decision = self._decision, None
        decision.report(score)
