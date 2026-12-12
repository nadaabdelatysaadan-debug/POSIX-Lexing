"""
POSIX lexing with derivatives of regular expressions.

A Python implementation of the lexer from Christian Urban, "POSIX Lexing with
Derivatives of Regular Expressions", Journal of Automated Reasoning 67(3),
2023 (https://doi.org/10.1007/s10817-023-09667-1). The algorithm itself is due
to Sulzmann and Lu; Urban's paper gives the clean formulation this file follows.

The whole idea in one paragraph. To match a string against a regex we walk the
string left to right taking Brzozowski derivatives, r\\c ("r after eating the
character c"). When the string runs out, the regex we are left holding must be
able to match the empty string (that is what nullable tests). If it can, we
build a value for that empty match with mkeps, then walk back through the
derivative steps putting the characters back into the value with inj. The value
says which part of the regex matched which part of the string. The choices made
inside mkeps and inj are exactly the POSIX choices, so the value we get back is
the POSIX match.

Every function below is named after the paper's function, and the clauses carry
the paper's clause numbers where there is one, so the code can be read next to
the paper.

Run the tests:   python3 -m unittest test_posix_lexer -v
Try it by hand:  python3 demo.py
Read PLAN.md for the walkthrough in the order you would explain it out loud.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import FrozenSet, Optional, Tuple


# ---------------------------------------------------------------------------
# 1. Values
#
# The paper writes
#
#     v := Empty | Char c | Left v | Right v | Seq v1 v2 | Stars vs
#
# A value is not a boolean "it matched". It is a record of *how* it matched:
# which branch of an alternation was taken, how the string was split between
# the two halves of a concatenation, how many times a star looped and what each
# iteration matched. flatten() below turns a value back into the string it
# matched, which is the check that the value is telling the truth.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Value:
    """Base class for lexical values."""

    def __repr__(self) -> str:  # so printing a value in the REPL is readable
        return show_value(self)


@dataclass(frozen=True)
class VEmpty(Value):
    """Value of eps: the regex matched the empty string. Paper: Empty."""


@dataclass(frozen=True)
class VChar(Value):
    """Value of one character. Paper: Char c. Used for character sets too."""

    c: str


@dataclass(frozen=True)
class VLeft(Value):
    """Value of the left side of an alternation. Paper: Left v."""

    v: Value


@dataclass(frozen=True)
class VRight(Value):
    """Value of the right side of an alternation. Paper: Right v."""

    v: Value


@dataclass(frozen=True)
class VSeq(Value):
    """Value of a concatenation: one value per half. Paper: Seq v1 v2."""

    left: Value
    right: Value


@dataclass(frozen=True)
class VStars(Value):
    """Value of a star (and of bounded repetition): one value per iteration.

    Paper: Stars vs. The paper requires every element of vs to flatten to a
    non-empty string, except in the degenerate case where the whole thing
    matches the empty string (then vs is empty). We never build anything else,
    because a star only ever gets a value from consuming a character.
    """

    vs: Tuple[Value, ...]


def flatten(v: Value) -> str:
    """The string a value stands for. Paper: |v|."""
    if isinstance(v, VEmpty):
        return ""
    if isinstance(v, VChar):
        return v.c
    if isinstance(v, (VLeft, VRight)):
        return flatten(v.v)
    if isinstance(v, VSeq):
        return flatten(v.left) + flatten(v.right)
    if isinstance(v, VStars):
        return "".join(flatten(x) for x in v.vs)
    raise TypeError(f"not a value: {v!r}")


def _show_char(c: str) -> str:
    """Print a character bare if that is unambiguous, quoted otherwise."""
    if c.isalnum() or c in "_@%:;,/=-":
        return c
    if c == "'":
        return "'\\''"
    if c == "\\":
        return "'\\\\'"
    named = {"\n": "'\\n'", "\t": "'\\t'", "\r": "'\\r'", "\0": "'\\0'"}
    if c in named:
        return named[c]
    return "'" + c + "'"


def show_value(v: Value) -> str:
    """Readable form of a value, close to the paper's notation."""
    if isinstance(v, VEmpty):
        return "Empty"
    if isinstance(v, VChar):
        return f"Char {_show_char(v.c)}"
    if isinstance(v, VLeft):
        return f"Left ({show_value(v.v)})"
    if isinstance(v, VRight):
        return f"Right ({show_value(v.v)})"
    if isinstance(v, VSeq):
        return f"Seq ({show_value(v.left)}) ({show_value(v.right)})"
    if isinstance(v, VStars):
        inner = ", ".join(show_value(x) for x in v.vs)
        return f"Stars [{inner}]"
    raise TypeError(f"not a value: {v!r}")


# ---------------------------------------------------------------------------
# 2. Regular expressions
#
# The paper writes
#
#     r := 0 | 1 | c | r1 + r2 | r1 . r2 | r* | JcsK | r{n} | r{..n} | r{n..} | r{n..m}
#
# 0 is the regex that matches nothing, 1 (eps) matches only the empty string,
# c is one literal character, JcsK is a character set.
#
# All four bounded repetitions share one constructor, Rep(inner, low, high):
#
#     r{n}    ->  Rep(r, n, n)
#     r{..n}  ->  Rep(r, 0, n)
#     r{n..}  ->  Rep(r, n, None)     (None means "no upper bound")
#     r{n..m} ->  Rep(r, n, m)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Regex:
    """Base class for regular expressions."""

    def __repr__(self) -> str:
        return show(self)


@dataclass(frozen=True)
class Empty(Regex):
    """The regex that matches no string at all. Paper: 0."""


@dataclass(frozen=True)
class Eps(Regex):
    """The regex that matches only the empty string. Paper: 1."""


@dataclass(frozen=True)
class Chr(Regex):
    """One literal character. Paper: c."""

    c: str


@dataclass(frozen=True)
class Charset(Regex):
    """A character set. Paper: JcsK.

    negated=True is our extension for lexer-ish syntax like [^abc]: the set
    then means "every character except these". Membership is still a finite
    test, which is all the derivative needs.
    """

    chars: FrozenSet[str]
    negated: bool = False

    def contains(self, c: str) -> bool:
        return (c not in self.chars) if self.negated else (c in self.chars)


@dataclass(frozen=True)
class Cat(Regex):
    """Concatenation. Paper: r1 . r2."""

    left: Regex
    right: Regex


@dataclass(frozen=True)
class Alt(Regex):
    """Alternation. Paper: r1 + r2."""

    left: Regex
    right: Regex


@dataclass(frozen=True)
class Star(Regex):
    """Kleene star. Paper: r*."""

    inner: Regex


@dataclass(frozen=True)
class Rep(Regex):
    """Bounded repetition. Paper: r{n}, r{..n}, r{n..}, r{n..m}."""

    inner: Regex
    low: int
    high: Optional[int] = None


def _show_charset(chars: FrozenSet[str]) -> str:
    """Print the inside of a character set, collapsing runs into ranges.

    [a-z] prints as a-z rather than as the whole alphabet, so the demo output
    stays readable and the printed regex still parses back to the same set.
    """
    ordered = sorted(chars)
    out = []
    i = 0
    while i < len(ordered):
        j = i
        while j + 1 < len(ordered) and ord(ordered[j + 1]) == ord(ordered[j]) + 1:
            j += 1
        run = ordered[i : j + 1]
        if len(run) >= 3 and run[0].isalnum() and run[-1].isalnum():
            out.append(f"{run[0]}-{run[-1]}")
        else:
            out.extend(_show_char(c) for c in run)
        i = j + 1
    return "".join(out)


def show(r: Regex) -> str:
    """Pretty-print a regex in the paper's notation.

    The output parses back with parse(), so it is safe to paste into the REPL.
    Precedence: alternation loosest, then concatenation, then postfix.
    """
    if isinstance(r, Empty):
        return "\u2205"  # empty set
    if isinstance(r, Eps):
        return "\u03b5"  # epsilon
    if isinstance(r, Chr):
        return _show_char(r.c)
    if isinstance(r, Charset):
        body = _show_charset(r.chars)
        return "[" + ("^" if r.negated else "") + body + "]"
    if isinstance(r, Alt):
        return f"{show_alt_side(r.left)}|{show_alt_side(r.right)}"
    if isinstance(r, Cat):
        return f"{show_cat_side(r.left)}\u00b7{show_cat_side(r.right)}"
    if isinstance(r, Star):
        return f"{show_atom(r.inner)}*"
    if isinstance(r, Rep):
        low, high = r.low, r.high
        if high is None:
            bounds = f"{low},"
        elif low == high:
            bounds = f"{low}"
        else:
            bounds = f"{low},{high}"
        return f"{show_atom(r.inner)}{{{bounds}}}"
    raise TypeError(f"not a regex: {r!r}")


def show_alt_side(r: Regex) -> str:
    """Print r as the side of an alternation: only alternations need parens."""
    return f"({show(r)})" if isinstance(r, Alt) else show(r)


def show_cat_side(r: Regex) -> str:
    """Print r as the side of a concatenation: alternations need parens."""
    return f"({show(r)})" if isinstance(r, Alt) else show(r)


def show_atom(r: Regex) -> str:
    """Print r under a postfix operator: alternations and concatenations need parens."""
    return f"({show(r)})" if isinstance(r, (Alt, Cat)) else show(r)


# ---------------------------------------------------------------------------
# 3. A small POSIX-ish parser
#
#     alt     := cat ('|' cat)*
#     cat     := rep+                      (juxtaposition; '.' also accepted)
#     rep     := atom ('*' | '+' | '?' | '{' bounds '}')*
#     bounds  := n | n ',' | n ',' m | ',' m
#     atom    := '(' alt ')' | eps | empty | '[' set ']' | '\' char | char
#
# '+' and '?' are not in the paper's core syntax; they are rewritten here into
# r.r* and r|eps. That is a rewrite on regexes, not on derivatives, so it is
# safe: it does not change the shape of a derivative or the value that goes
# with it. (Rewriting derivatives is the thing we are deliberately not doing;
# see PLAN.md.)
# ---------------------------------------------------------------------------


class ParseError(ValueError):
    """Raised when the regex text is malformed."""


def parse(text: str) -> Regex:
    """Parse a regex from text."""
    tokens = _tokenize(text)
    pos, r = _parse_alt(tokens, 0)
    if pos != len(tokens):
        raise ParseError(f"unexpected {tokens[pos]!r} at end of {text!r}")
    return r


def _tokenize(text: str) -> list:
    """Split text into single-character tokens, with escapes already resolved.

    A token is a tuple (kind, value) where kind is 'char', 'set', or 'op'.
    Escapes like \\* become a 'char' token holding '*'.
    """
    tokens = []
    i = 0
    while i < len(text):
        c = text[i]
        if c == "\\":
            if i + 1 >= len(text):
                raise ParseError("text ends with a backslash")
            nxt = text[i + 1]
            named = {"n": "\n", "t": "\t", "r": "\r", "0": "\0"}
            tokens.append(("char", named.get(nxt, nxt)))
            i += 2
        elif c in "()|*+?{},":
            tokens.append(("op", c))
            i += 1
        elif c in ".\u00b7":
            # '.' or the middle dot that show() prints mean concatenation, so
            # you can write a.b or a·b instead of just ab. A literal dot has
            # to be escaped: \\.
            tokens.append(("op", "\u00b7"))
            i += 1
        elif c == "[":
            charset, i = _parse_charset(text, i)
            tokens.append(("set", charset))
        elif c == "\u03b5" or text.startswith("eps", i):
            tokens.append(("op", "\u03b5"))
            i += 1 if c == "\u03b5" else 3
        elif c == "\u2205" or text.startswith("empty", i):
            tokens.append(("op", "\u2205"))
            i += 1 if c == "\u2205" else 5
        elif c in "'\"":
            # quoted single character, as printed by show()
            j = i + 1
            if j < len(text) and text[j] == "\\":
                if j + 1 >= len(text):
                    raise ParseError(f"unterminated quote in {text!r}")
                named = {"n": "\n", "t": "\t", "r": "\r", "0": "\0"}
                body = named.get(text[j + 1], text[j + 1])
                j += 2
            else:
                if j >= len(text):
                    raise ParseError(f"unterminated quote in {text!r}")
                body = text[j]
                j += 1
            if j >= len(text) or text[j] != c:
                raise ParseError(
                    f"a quote must hold exactly one character: {text[i:j]!r}"
                )
            tokens.append(("char", body))
            i = j + 1
        else:
            tokens.append(("char", c))
            i += 1
    return tokens


def _parse_charset(text: str, i: int):
    """Parse [..] or [^..] starting at text[i] == '['. Returns (Charset, next_i)."""
    assert text[i] == "["
    i += 1
    negated = False
    if i < len(text) and text[i] == "^":
        negated = True
        i += 1
    chars = set()
    while i < len(text) and text[i] != "]":
        if text[i] == "\\":
            if i + 1 >= len(text):
                raise ParseError("text ends with a backslash in a character set")
            chars.add(text[i + 1])
            i += 2
            continue
        # range like a-z
        if i + 2 < len(text) and text[i + 1] == "-" and text[i + 2] != "]":
            lo, hi = text[i], text[i + 2]
            if ord(lo) > ord(hi):
                raise ParseError(f"bad range {lo}-{hi} in character set")
            chars.update(chr(n) for n in range(ord(lo), ord(hi) + 1))
            i += 3
            continue
        chars.add(text[i])
        i += 1
    if i >= len(text):
        raise ParseError("unterminated character set")
    return Charset(frozenset(chars), negated), i + 1  # skip ']'


def _parse_alt(tokens, pos: int):
    pos, left = _parse_cat(tokens, pos)
    while pos < len(tokens) and tokens[pos] == ("op", "|"):
        pos, right = _parse_cat(tokens, pos + 1)
        left = Alt(left, right)
    return pos, left


def _parse_cat(tokens, pos: int):
    pos, left = _parse_rep(tokens, pos)
    while True:
        # skip an optional explicit '.' / middle dot between juxtaposed pieces
        if pos < len(tokens) and tokens[pos] == ("op", "\u00b7"):
            pos += 1
        if pos >= len(tokens):
            break
        kind, value = tokens[pos]
        if kind == "op" and value in ")|}":
            break
        if kind == "op" and value in "*+?":
            raise ParseError(f"postfix {value!r} with nothing in front of it")
        pos, right = _parse_rep(tokens, pos)
        left = Cat(left, right)
    return pos, left


def _parse_rep(tokens, pos: int):
    pos, r = _parse_atom(tokens, pos)
    while pos < len(tokens) and tokens[pos][0] == "op":
        op = tokens[pos][1]
        if op == "*":
            r = Star(r)
            pos += 1
        elif op == "+":
            # one or more = r . r*
            r = Cat(r, Star(r))
            pos += 1
        elif op == "?":
            # optional = r | eps
            r = Alt(r, Eps())
            pos += 1
        elif op == "{":
            pos, low, high = _parse_bounds(tokens, pos + 1)
            if high is not None and high < low:
                raise ParseError(f"bad repetition bounds {{{low},{high}}}")
            r = Rep(r, low, high)
        else:
            break
    return pos, r


def _parse_bounds(tokens, pos: int):
    """Parse the inside of {..}: n | n, | n,m | ,m | ..m. Returns (pos, low, high).

    A '.' arrives as the concatenation token ('op', '\u00b7'), so the two-dot
    form r{..n} is read from those tokens here.
    """

    def is_dot(token):
        return token == ("op", "\u00b7")

    def is_number(token):
        return token[0] == "char" and token[1].isdigit()

    low = None
    if pos < len(tokens) and is_number(tokens[pos]):
        low = int(tokens[pos][1])
        pos += 1
    if pos < len(tokens) and tokens[pos] == ("op", "}"):
        if low is None:
            raise ParseError("{} with no numbers")
        return pos + 1, low, low
    high = None
    if pos < len(tokens) and is_dot(tokens[pos]):
        # the two-dot form: {..m}
        if pos + 1 >= len(tokens) or not is_dot(tokens[pos + 1]):
            raise ParseError("expected '..' in repetition bounds")
        pos += 2
        if pos < len(tokens) and is_number(tokens[pos]):
            high = int(tokens[pos][1])
            pos += 1
        if pos >= len(tokens) or tokens[pos] != ("op", "}"):
            raise ParseError("unterminated repetition bounds")
        return pos + 1, 0 if low is None else low, high
    if pos < len(tokens) and tokens[pos] == ("op", ","):
        pos += 1
        if pos < len(tokens) and is_number(tokens[pos]):
            high = int(tokens[pos][1])
            pos += 1
        if pos >= len(tokens) or tokens[pos] != ("op", "}"):
            raise ParseError("unterminated repetition bounds")
        return pos + 1, 0 if low is None else low, high
    raise ParseError("expected ',' , '..' or '}' in repetition bounds")


def _parse_atom(tokens, pos: int):
    if pos >= len(tokens):
        raise ParseError("unexpected end of regex")
    kind, value = tokens[pos]
    if kind == "char":
        return pos + 1, Chr(value)
    if kind == "set":
        return pos + 1, value
    if (kind, value) == ("op", "("):
        pos, r = _parse_alt(tokens, pos + 1)
        if pos >= len(tokens) or tokens[pos] != ("op", ")"):
            raise ParseError("missing ')'")
        return pos + 1, r
    if (kind, value) == ("op", "\u03b5"):
        return pos + 1, Eps()
    if (kind, value) == ("op", "\u2205"):
        return pos + 1, Empty()
    raise ParseError(f"unexpected {value!r}")


# ---------------------------------------------------------------------------
# 4. nullable
#
# nullable r = can r match the empty string? Paper section 2.
#
#     nullable 0        = False
#     nullable 1        = True
#     nullable c        = False
#     nullable (r1+r2)  = nullable r1 or nullable r2
#     nullable (r1.r2)  = nullable r1 and nullable r2
#     nullable (r*)     = True
#     nullable JcsK     = False
# ---------------------------------------------------------------------------


def nullable(r: Regex) -> bool:
    if isinstance(r, Empty):
        return False
    if isinstance(r, Eps):
        return True
    if isinstance(r, Chr):
        return False
    if isinstance(r, Charset):
        return False
    if isinstance(r, Alt):
        return nullable(r.left) or nullable(r.right)
    if isinstance(r, Cat):
        return nullable(r.left) and nullable(r.right)
    if isinstance(r, Star):
        return True
    if isinstance(r, Rep):
        # r{n..m} matches the empty string only if it is allowed to repeat
        # fewer than once, i.e. only if the lower bound is 0 (and the interval
        # is not empty).
        if r.high is not None and r.high < r.low:
            return False
        return r.low == 0 or nullable(r.inner)
    raise TypeError(f"not a regex: {r!r}")


# ---------------------------------------------------------------------------
# 5. derivative
#
# The derivative r\c is the regex that matches what is left to match after
# eating one character c. Paper section 2:
#
#     (r1+r2)\c  = (r1\c) + (r2\c)
#     (r1.r2)\c  = if nullable r1 then (r1\c).r2 + (r2\c) else (r1\c).r2
#     (r*)\c     = (r\c).r*
#
# The 'if nullable r1' is the interesting one. If r1 can match nothing, then
# after eating c we might still be inside r1 (left branch), or r1 might have
# contributed nothing at all and c belonged to r2 (right branch). Both
# possibilities have to stay in the derivative, and inj sorts them out later
# by looking at which shape the value has.
# ---------------------------------------------------------------------------


def derivative(r: Regex, c: str) -> Regex:
    """Brzozowski derivative of r with respect to the single character c."""
    if isinstance(r, Empty):
        return Empty()
    if isinstance(r, Eps):
        return Empty()
    if isinstance(r, Chr):
        return Eps() if r.c == c else Empty()
    if isinstance(r, Charset):
        return Eps() if r.contains(c) else Empty()
    if isinstance(r, Alt):
        return Alt(derivative(r.left, c), derivative(r.right, c))
    if isinstance(r, Cat):
        left = derivative(r.left, c)
        if nullable(r.left):
            return Alt(Cat(left, r.right), derivative(r.right, c))
        return Cat(left, r.right)
    if isinstance(r, Star):
        return Cat(derivative(r.inner, c), r)
    if isinstance(r, Rep):
        inner, low, high = r.inner, r.low, r.high
        d = derivative(inner, c)
        if high is not None and high < low:
            return Empty()
        if high is not None and low == 0:
            # r{..m}: eat one, and now we may use at most m-1 more
            if high == 0:
                return Empty()
            return Cat(d, Rep(inner, 0, high - 1))
        if high is None and low == 0:
            # r{0..}: same as r*
            return Cat(d, Star(inner))
        if high is None:
            return Cat(d, Rep(inner, low - 1, None))
        return Cat(d, Rep(inner, low - 1, high - 1))
    raise TypeError(f"not a regex: {r!r}")


def derivative_string(r: Regex, s: str) -> Regex:
    """Derivative with respect to a whole string: r\\[].  = r, r\\(c::s) = (r\\c)\\s."""
    for c in s:
        r = derivative(r, c)
    return r


# ---------------------------------------------------------------------------
# 6. mkeps
#
# If nullable r holds, mkeps r builds a value for how r matches the empty
# string. Paper section 3:
#
#     mkeps 1        = Empty
#     mkeps (r1.r2)  = Seq (mkeps r1) (mkeps r2)
#     mkeps (r1+r2)  = if nullable r1 then Left (mkeps r1) else Right (mkeps r2)
#     mkeps (r*)     = Stars []
#
# The alternation clause is already a POSIX decision: when both sides can match
# the empty string, POSIX prefers the left one. That is the "Priority Rule" from
# the paper's introduction, and it is why a|a on "a" comes back as Left.
#
# For bounded repetition we build the shortest list of values we can get away
# with: the lower bound many copies (the paper, section 6).
# ---------------------------------------------------------------------------


def mkeps(r: Regex) -> Value:
    """A value witnessing that r matches the empty string. Requires nullable r."""
    if isinstance(r, Eps):
        return VEmpty()
    if isinstance(r, Cat):
        return VSeq(mkeps(r.left), mkeps(r.right))
    if isinstance(r, Alt):
        if nullable(r.left):
            return VLeft(mkeps(r.left))
        return VRight(mkeps(r.right))
    if isinstance(r, Star):
        return VStars(())
    if isinstance(r, Rep):
        if r.high is not None and r.high < r.low:
            raise ValueError(f"mkeps on {show(r)}, which matches nothing")
        return VStars(tuple(mkeps(r.inner) for _ in range(r.low)))
    raise ValueError(
        f"mkeps called on {show(r)}, which cannot match the empty string "
        "(mkeps is only defined for nullable regexes)"
    )


# ---------------------------------------------------------------------------
# 7. inj
#
# inj r c v takes a value v for the derivative r\c and rebuilds a value for r:
# it puts the character c back in front. This is the inverse of the derivative,
# but on values. Paper section 3, clauses (1)-(8):
#
#  (1) inj d c (Empty)                  = Char c
#  (2) inj JcsK c (Empty)               = Char c
#  (3) inj (r1+r2) c (Left v1)          = Left (inj r1 c v1)
#  (4) inj (r1+r2) c (Right v2)         = Right (inj r2 c v2)
#  (5) inj (r1.r2) c (Seq v1 v2)        = Seq (inj r1 c v1) v2
#  (6) inj (r1.r2) c (Left (Seq v1 v2)) = Seq (inj r1 c v1) v2
#  (7) inj (r1.r2) c (Right v2)         = Seq (mkeps r1) (inj r2 c v2)
#  (8) inj (r*) c (Seq v (Stars vs))    = Stars (inj r c v :: vs)
#
# Why clause (7) has to call mkeps. In the concatenation case the derivative is
# an alternation whenever nullable r1 holds:
#
#     (r1.r2)\c = (r1\c).r2  +  (r2\c)
#
# The right branch means: none of c went into r1, the whole character was eaten
# by r2. So in the value for r1.r2, the first half has to be *some* value of r1,
# and the only one we know exists is the one for matching nothing. That value is
# exactly mkeps r1. If we wrote Empty there instead, or reused something from
# the derivative, the value would be wrong: its flattened string would lose
# whatever r1 really matched, or it would not even be a value of r1 at all.
# Test test_epsilon_or_a_then_a_uses_mkeps_inside_inj is this case: (eps|a).a
# on "a" takes the right branch, and the Left (Empty) in the answer is the
# mkeps of (eps|a).
# ---------------------------------------------------------------------------


def inj(r: Regex, c: str, v: Value) -> Value:
    """Put the character c back into v, a value of r\\c, to get a value of r."""
    # (1) and (2): a single character. The derivative is eps only when c was
    # the character we were looking for (or was in the set), so we only get here
    # with v = Empty, and the value is Char c.
    if isinstance(r, Chr):
        _expect(v, VEmpty, r, c)
        return VChar(c)
    if isinstance(r, Charset):
        _expect(v, VEmpty, r, c)
        return VChar(c)

    # (3) and (4): alternation. The value says which side was taken.
    if isinstance(r, Alt):
        if isinstance(v, VLeft):
            return VLeft(inj(r.left, c, v.v))
        if isinstance(v, VRight):
            return VRight(inj(r.right, c, v.v))
        raise _bad_value(r, c, v)

    # (5), (6) and (7): concatenation.
    if isinstance(r, Cat):
        if isinstance(v, VSeq):
            # derivative was (r1\c).r2, the plain case
            return VSeq(inj(r.left, c, v.left), v.right)
        if isinstance(v, VLeft):
            # derivative was (r1\c).r2 + (r2\c) and we are on the left: the
            # value is a Seq of a value of r1\c and a value of r2
            inner = v.v
            if not isinstance(inner, VSeq):
                raise _bad_value(r, c, v)
            return VSeq(inj(r.left, c, inner.left), inner.right)
        if isinstance(v, VRight):
            # derivative took the right branch: r1 matched nothing, so the
            # value for r1 has to be built from scratch by mkeps (clause 7)
            return VSeq(mkeps(r.left), inj(r.right, c, v.v))
        raise _bad_value(r, c, v)

    # (8): star. The derivative of r* is (r\c).r*, so the value is a Seq of the
    # value for this iteration and the Stars value for the rest.
    if isinstance(r, Star):
        if isinstance(v, VSeq) and isinstance(v.right, VStars):
            return VStars((inj(r.inner, c, v.left),) + v.right.vs)
        raise _bad_value(r, c, v)

    # Bounded repetition: same shape as the star clause, because the derivative
    # of a bounded repetition is also (r\c) followed by "the rest of them".
    if isinstance(r, Rep):
        if isinstance(v, VSeq) and isinstance(v.right, VStars):
            return VStars((inj(r.inner, c, v.left),) + v.right.vs)
        raise _bad_value(r, c, v)

    raise TypeError(f"not a regex: {r!r}")


def _expect(v: Value, cls, r: Regex, c: str) -> None:
    if not isinstance(v, cls):
        raise _bad_value(r, c, v)


def _bad_value(r: Regex, c: str, v: Value) -> ValueError:
    return ValueError(
        f"inj: {show_value(v)} is not a value of the derivative of {show(r)} "
        f"by {_show_char(c)} - the regex and the value disagree"
    )


# ---------------------------------------------------------------------------
# 8. The lexer
#
# Paper section 3:
#
#     lexer r []       = if nullable r then Some (mkeps r) else None
#     lexer r (c :: s) = case lexer (r\c) s of
#                          None   => None
#                        | Some v => Some (inj r c v)
#
# So: eat characters going down the derivative chain, then build the value on
# the way back up. None means "no match".
# ---------------------------------------------------------------------------


def lex_recursive(r: Regex, s: str) -> Optional[Value]:
    """The paper's clauses, transcribed literally.

        lexer r []       = if nullable r then Some (mkeps r) else None
        lexer r (c :: s) = case lexer (r\c) s of
                             None   => None
                           | Some v => Some (inj r c v)

    This is the version to read next to the paper. It recurses once per
    character, so it runs out of stack somewhere around 900 characters; the
    loop below is what the rest of the module uses, and a test checks that the
    two always agree.
    """
    if not s:
        return mkeps(r) if nullable(r) else None
    rest = lex_recursive(derivative(r, s[0]), s[1:])
    if rest is None:
        return None
    return inj(r, s[0], rest)


def lex(r: Regex, s: str) -> Optional[Value]:
    """Match s against r. Returns the POSIX value, or None if there is no match.

    The same algorithm as lex_recursive, written as a loop so long inputs do
    not hit Python's recursion limit. Phase one walks the string keeping the
    regex and the character at every step. Phase two: if the last derivative is
    nullable, mkeps gives it an empty value, and then the steps are replayed
    backwards with inj. If the last derivative is not nullable there is no
    match, and the answer is None.
    """
    steps = []
    for c in s:
        steps.append((r, c))
        r = derivative(r, c)
    if not nullable(r):
        return None
    v = mkeps(r)
    for r_here, c_here in reversed(steps):
        v = inj(r_here, c_here, v)
    return v


def lex_checked(r: Regex, s: str) -> Optional[Value]:
    """lex, plus the self-check: a successful value must flatten to the input.

    This is the property the paper proves (Lemma 4 and Proposition 2). We check
    it on every call, so any mistake in derivative/mkeps/inj shows up at once
    instead of quietly producing a plausible-looking wrong value.
    """
    v = lex(r, s)
    if v is not None and flatten(v) != s:
        raise AssertionError(
            f"bad value: {show(r)} on {s!r} gave {show_value(v)}, "
            f"which flattens to {flatten(v)!r}"
        )
    return v


def match(r: Regex, s: str) -> Optional[Value]:
    """Match s against r: the POSIX value, or None if there is no match.

    Same as lex(); this is the name to use when talking about the assignment's
    "match function". It returns a value, not a boolean, on purpose: a boolean
    throws away which part of the regex matched which part of the string.
    """
    return lex(r, s)


def accepts(r: Regex, s: str) -> bool:
    """Plain yes/no matching, when the value itself is not interesting."""
    return lex(r, s) is not None


def match_text(pattern: str, s: str) -> Optional[Value]:
    """Convenience: parse the pattern, then lex s against it."""
    return lex_checked(parse(pattern), s)
