"""The networks of an `ExpertNetwork`, as copies of what they are now."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

    from elisa_learn import MultilayerGLE
    from elisa_learn.experts import ExpertNetwork


def within(experts: ExpertNetwork, expert: int) -> ExpertNetwork | None:
    """An expert that is a mixture itself, or None for a network."""
    try:
        return experts.inner(expert)
    except ValueError:
        return None


def places(experts: ExpertNetwork) -> Iterator[tuple[ExpertNetwork, int | None]]:
    """Where the router is, and then every expert or the networks in it: in which mixture, and which expert, or None for a router."""
    yield experts, None
    for expert in range(len(experts)):
        inner = within(experts, expert)
        if inner is None:
            yield experts, expert
        else:
            yield from places(inner)


def networks(experts: ExpertNetwork) -> Iterator[MultilayerGLE]:
    """The router, and then every expert or the networks in it."""
    for mixture, expert in places(experts):
        yield mixture.router() if expert is None else mixture.network(expert)


def put_back(experts: ExpertNetwork, number: int, network: MultilayerGLE) -> None:
    """Let a network take the place of the one that `networks` lists under this number."""
    mixture, expert = list(places(experts))[number]
    if expert is None:
        mixture.replace_router(network)
    else:
        mixture.replace(expert, network)
