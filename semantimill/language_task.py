"""Bounded instruction parser for language-conditioned pick-and-place.

Accepted grammar (case-insensitive, any whitespace between words, one optional
final full stop)::

    Put the <colour> <shape> into the <container>
    Put the <shape> into the <container>

Colours are teal, orange and blue; shapes are circle, square and triangle;
containers are cup and pocket. Anything else is refused with
:class:`InstructionRefused`, which names the offending token. Nothing is
guessed, corrected or completed. This module observes no camera and controls
no robot.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any

from .shape_sorting import Shape


class Colour(str, Enum):
    """Referent and destination colours for the language task.

    Values match :class:`semantimill.shape_sorting.ShapeColor` where they
    overlap. Blue exists only here because the V1/V2 vision configuration
    requires a calibrated threshold for every ``ShapeColor`` member.
    """

    TEAL = "teal"
    ORANGE = "orange"
    BLUE = "blue"


class Container(str, Enum):
    CUP = "cup"
    POCKET = "pocket"


class RefusalReason(str, Enum):
    NOT_A_STRING = "not_a_string"
    EMPTY = "empty"
    NEGATION = "negation"
    EXTRA_CLAUSE = "extra_clause"
    UNSUPPORTED_CHARACTER = "unsupported_character"
    UNKNOWN_VERB = "unknown_verb"
    MISSING_ARTICLE = "missing_article"
    UNKNOWN_COLOUR = "unknown_colour"
    UNKNOWN_SHAPE = "unknown_shape"
    MISSING_PREPOSITION = "missing_preposition"
    UNKNOWN_CONTAINER = "unknown_container"
    INCOMPLETE = "incomplete"
    UNEXPECTED_TOKEN = "unexpected_token"


class InstructionRefused(ValueError):
    """Raised for any instruction outside the bounded grammar."""

    def __init__(self, reason: RefusalReason, token: str | None, message: str):
        super().__init__(message)
        self.reason = reason
        self.token = token


@dataclass(frozen=True, slots=True)
class Referent:
    """What to pick up. At least one of ``shape`` or ``category`` is set."""

    colour: Colour | None = None
    shape: Shape | None = None
    category: str | None = None

    def __post_init__(self) -> None:
        if self.colour is not None and not isinstance(self.colour, Colour):
            raise ValueError("referent colour must be a Colour or None")
        if self.shape is not None and not isinstance(self.shape, Shape):
            raise ValueError("referent shape must be a Shape or None")
        if self.category is not None and (
            not isinstance(self.category, str) or not self.category.strip()
        ):
            raise ValueError("referent category must be a non-empty string or None")
        if self.shape is None and self.category is None:
            raise ValueError("referent needs a shape or a category")


@dataclass(frozen=True, slots=True)
class Destination:
    """Where to put the referent."""

    category: Container
    colour: Colour | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.category, Container):
            raise ValueError("destination category must be a Container")
        if self.colour is not None and not isinstance(self.colour, Colour):
            raise ValueError("destination colour must be a Colour or None")


@dataclass(frozen=True, slots=True)
class TaskSpec:
    referent: Referent
    destination: Destination

    def __post_init__(self) -> None:
        if not isinstance(self.referent, Referent):
            raise ValueError("referent must be a Referent")
        if not isinstance(self.destination, Destination):
            raise ValueError("destination must be a Destination")


_COLOURS = {item.value: item for item in Colour}
_SHAPES = {item.value: item for item in Shape}
_CONTAINERS = {item.value: item for item in Container}
_NEGATIONS = frozenset(
    {"not", "no", "never", "dont", "without", "except", "nor", "neither"}
)
_CLAUSE_WORDS = frozenset(
    {"and", "then", "or", "but", "after", "before", "while", "also", "if", "unless", "until"}
)
_CLAUSE_PUNCTUATION = frozenset({",", ";", ":"})
_TOKEN = re.compile(r"[a-z0-9']+|\S")
_WORD = re.compile(r"[a-z0-9']+")
_GRAMMAR_HINT = (
    "use 'Put the [teal|orange|blue] <circle|square|triangle> into the <cup|pocket>'"
)


def _refuse(reason: RefusalReason, token: str | None, problem: str) -> InstructionRefused:
    return InstructionRefused(reason, token, f"{problem}; {_GRAMMAR_HINT}")


def _tokenize(instruction: str) -> list[str]:
    text = instruction.casefold().replace("\u2019", "'")
    return _TOKEN.findall(text)


def parse_task_instruction(instruction: Any) -> TaskSpec:
    """Parse one instruction into a :class:`TaskSpec` or raise :class:`InstructionRefused`."""

    if not isinstance(instruction, str):
        raise _refuse(
            RefusalReason.NOT_A_STRING,
            type(instruction).__name__,
            f"instruction must be a string, got {type(instruction).__name__!r}",
        )
    tokens = _tokenize(instruction)
    if not tokens:
        raise _refuse(RefusalReason.EMPTY, None, "instruction is empty")
    if tokens[-1] == ".":
        tokens.pop()
        if not tokens:
            raise _refuse(RefusalReason.EMPTY, None, "instruction is empty")

    for token in tokens:
        if token in _NEGATIONS or token.endswith("n't"):
            raise _refuse(RefusalReason.NEGATION, token, f"negation is not supported: {token!r}")
    for token in tokens:
        if token in _CLAUSE_WORDS or token in _CLAUSE_PUNCTUATION:
            raise _refuse(
                RefusalReason.EXTRA_CLAUSE, token, f"extra clauses are not supported: {token!r}"
            )
    for token in tokens:
        if not _WORD.fullmatch(token):
            raise _refuse(
                RefusalReason.UNSUPPORTED_CHARACTER, token, f"unsupported character: {token!r}"
            )

    position = 0

    def next_token(expected: str) -> str:
        if position >= len(tokens):
            raise _refuse(
                RefusalReason.INCOMPLETE,
                None,
                f"instruction ends early; expected {expected} after {tokens[-1]!r}",
            )
        return tokens[position]

    token = next_token("'put'")
    if token != "put":
        raise _refuse(RefusalReason.UNKNOWN_VERB, token, f"unsupported verb {token!r}; only 'put' is accepted")
    position += 1

    token = next_token("'the'")
    if token != "the":
        raise _refuse(
            RefusalReason.MISSING_ARTICLE, token, f"expected 'the' before the object, got {token!r}"
        )
    position += 1

    colour: Colour | None = None
    token = next_token("a colour or shape")
    if token in _COLOURS:
        colour = _COLOURS[token]
        position += 1
        token = next_token("a shape")
        if token not in _SHAPES:
            raise _refuse(RefusalReason.UNKNOWN_SHAPE, token, f"unknown shape {token!r}")
    elif token not in _SHAPES:
        following = tokens[position + 1] if position + 1 < len(tokens) else None
        if following == "into" or following is None:
            raise _refuse(RefusalReason.UNKNOWN_SHAPE, token, f"unknown shape {token!r}")
        raise _refuse(RefusalReason.UNKNOWN_COLOUR, token, f"unknown colour {token!r}")
    shape = _SHAPES[token]
    position += 1

    token = next_token("'into'")
    if token != "into":
        raise _refuse(
            RefusalReason.MISSING_PREPOSITION, token, f"expected 'into' after the object, got {token!r}"
        )
    position += 1

    token = next_token("'the'")
    if token != "the":
        raise _refuse(
            RefusalReason.MISSING_ARTICLE, token, f"expected 'the' before the container, got {token!r}"
        )
    position += 1

    token = next_token("a container")
    if token not in _CONTAINERS:
        raise _refuse(RefusalReason.UNKNOWN_CONTAINER, token, f"unknown container {token!r}")
    container = _CONTAINERS[token]
    position += 1

    if position < len(tokens):
        extra = tokens[position]
        raise _refuse(
            RefusalReason.UNEXPECTED_TOKEN, extra, f"unexpected token {extra!r} after the container"
        )

    return TaskSpec(
        referent=Referent(colour=colour, shape=shape),
        destination=Destination(category=container),
    )
