"""Claims about numbers, or about arrays of one fixed size, entry by entry.

radiomax's formulas act on each pixel alone, so a claim about one pixel's numbers
holds for an array of any shape. noether replays the function on those numbers.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable
from typing import Any
from unittest import mock

import jax.numpy as jnp
import noether


def claim(
    *numbers: str,
    shapes: dict[str, tuple[int, ...]] | None = None,
    positive: tuple[str, ...] = (),
    within: dict[str, tuple[float, float]] | None = None,
    given: tuple[Callable[..., Any], ...] = (),
    never_positive: bool = False,
    false: bool = False,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Claim that the decorated function is 0 for every value of its arguments.

    noether collects what the decorator returns from the module's globals, so
    decorate at the top level.

    Args:
        *numbers: The arguments that are one number.
        shapes: The shape of each argument that is an array.
        positive: The numbers that are assumed positive.
        within: The numbers assumed strictly between two bounds.
        given: What else is assumed, each a noether comparison of some of the
            numbers, by name.
        never_positive: Claim that the function is ``<= 0`` instead.
        false: The claim does not hold, and its proof must fail.

    Returns:
        A decorator for a function of the arguments that returns a scalar.
    """
    every = {number: () for number in numbers} | (shapes or {})
    # one hypothesis per comparison: Lean uses them more readily than a conjunction
    assumed = [_compared(name, noether.gt, 0.0) for name in positive]
    for name, (low, high) in (within or {}).items():
        assumed += [_compared(name, noether.gt, low), _compared(name, noether.lt, high)]
    assumed += given

    def register(residual: Callable[..., Any]) -> Callable[..., Any]:
        return _register(residual, every, assumed, never_positive, false)

    return register


def real_logaddexp() -> Any:
    """Trace ``logaddexp`` as what it is in exact arithmetic, log(eᵃ + eᵇ).

    JAX computes it through ``log1p`` for the sake of rounding, which a proof
    leaves out and noether does not know.
    """
    return mock.patch.object(
        jnp, "logaddexp", lambda a, b: jnp.log(jnp.exp(a) + jnp.exp(b))
    )


def _compared(name: str, compare: Callable[..., Any], bound: float) -> Callable:
    """The hypothesis that compares one number with a bound."""

    def hypothesis(**values: Any) -> Any:
        return compare(values[name], bound)

    parameter = inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    hypothesis.__signature__ = inspect.Signature([parameter])
    return hypothesis


def _register(
    residual: Callable[..., Any],
    shapes: dict[str, tuple[int, ...]],
    assumed: list[Callable[..., Any]],
    never_positive: bool,
    false: bool,
) -> Callable[..., Any]:
    """Hand noether the scalar form of ``residual``, under its name."""
    name = residual.__name__
    entries = {
        argument: [f"{argument}{i}" for i in range(math.prod(shape))]
        if shape
        else [argument]
        for argument, shape in shapes.items()
    }
    names = [entry for group in entries.values() for entry in group]

    def on_scalars(*values: Any) -> Any:
        value = dict(zip(names, values, strict=True))
        arrays = {
            argument: jnp.stack([value[entry] for entry in entries[argument]]).reshape(
                shape
            )
            for argument, shape in shapes.items()
        }
        return residual(**arrays)

    run = noether.unrolled(on_scalars)

    def kernel(*args: Any, **kwargs: Any) -> Any:
        return run(*args, *(kwargs[entry] for entry in names[len(args) :]))

    parameter = inspect.Parameter
    kernel.__name__ = name
    kernel.__signature__ = inspect.Signature(  # noether reads the names
        [parameter(entry, parameter.POSITIONAL_OR_KEYWORD) for entry in names]
    )

    def statement(scalar: Callable[..., Any], /, **scalars: Any) -> Any:
        compare = noether.le if never_positive else noether.eq
        return compare(scalar(**scalars), 0.0)

    key = "never_positive" if never_positive else "is_zero"
    return noether.prove(
        kernel,
        noether.Custom(build=statement, name=key),
        shapes={entry: () for entry in names},
        assume=assumed,
        expect_fail=[f"{name}_{key}"] if false else [],
    )
