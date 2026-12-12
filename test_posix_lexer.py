"""
Tests for posix_lexer.py.

Run with:  python3 -m unittest test_posix_lexer -v

The four cases the assignment asks for each have their own test class. The
last two are randomised checks: one compares the loop in lex() with the
paper's recursive clauses, the other compares our yes/no answer with Python's
own re module. Those are the cheapest ways to catch a mistake in nullable or
derivative that the hand-written cases happen to miss.
"""

import random
import re
import unittest

from posix_lexer import (
    Alt,
    Cat,
    Chr,
    Charset,
    Empty,
    Eps,
    Rep,
    Star,
    VChar,
    VEmpty,
    VLeft,
    VRight,
    VSeq,
    VStars,
    accepts,
    derivative,
    derivative_string,
    flatten,
    lex,
    lex_checked,
    lex_recursive,
    match,
    mkeps,
    nullable,
    parse,
    show,
    show_value,
)


ALPHABET = "ab"  # the alphabet used by the randomised tests


def random_regex(rng, depth=0):
    """Build a random regex, staying small enough to run quickly."""
    if depth >= 3:
        return rng.choice([Chr("a"), Chr("b"), Eps()])
    kind = rng.choice(["char", "eps", "cat", "alt", "star", "set", "rep"])
    if kind == "char":
        return Chr(rng.choice(ALPHABET))
    if kind == "eps":
        return Eps()
    if kind == "cat":
        return Cat(random_regex(rng, depth + 1), random_regex(rng, depth + 1))
    if kind == "alt":
        return Alt(random_regex(rng, depth + 1), random_regex(rng, depth + 1))
    if kind == "star":
        return Star(random_regex(rng, depth + 1))
    if kind == "set":
        chars = frozenset(rng.sample(ALPHABET, rng.randint(1, 2)))
        return Charset(chars)
    low = rng.randint(0, 2)
    high = rng.choice([low, low + 1, None])
    return Rep(random_regex(rng, depth + 1), low, high)


class TestLiterals(unittest.TestCase):
    """A single character matches itself and nothing else."""

    def test_literal_match(self):
        self.assertEqual(lex(parse("a"), "a"), VChar("a"))

    def test_literal_rejection(self):
        self.assertIsNone(lex(parse("a"), "b"))

    def test_literal_rejects_longer_string(self):
        # "a" matches one character, not a prefix of a longer string
        self.assertIsNone(lex(parse("a"), "aa"))

    def test_two_characters_in_a_row(self):
        self.assertEqual(lex(parse("ab"), "ab"), VSeq(VChar("a"), VChar("b")))

    def test_match_returns_a_value_not_a_boolean(self):
        # match() is the assignment's match function: a value or None
        self.assertEqual(match(parse("a"), "a"), VChar("a"))
        self.assertIsNone(match(parse("a"), "b"))
        self.assertTrue(accepts(parse("a"), "a"))


class TestStarOnEmptyString(unittest.TestCase):
    """r* always matches the empty string, with no iterations."""

    def test_star_matches_empty_string(self):
        self.assertEqual(lex(parse("a*"), ""), VStars(()))

    def test_star_on_empty_regex_of_empty_set(self):
        # (nothing)* can still match the empty string: zero iterations
        self.assertEqual(lex(parse("\u2205*"), ""), VStars(()))

    def test_star_eats_every_character(self):
        self.assertEqual(
            lex(parse("a*"), "aaa"),
            VStars((VChar("a"), VChar("a"), VChar("a"))),
        )


class TestTieGoesLeft(unittest.TestCase):
    """When both sides of an alternation match, POSIX takes the left one."""

    def test_tied_alternation_returns_left_branch(self):
        # a|a on "a": both branches match. The value must say Left, because
        # mkeps/derivative always try the left side first (Priority Rule).
        self.assertEqual(lex(parse("a|a"), "a"), VLeft(VChar("a")))

    def test_tied_alternation_of_two_real_regexes(self):
        # (ab|ab) on "ab": same idea, one level down
        self.assertEqual(
            lex(parse("ab|ab"), "ab"),
            VLeft(VSeq(VChar("a"), VChar("b"))),
        )


class TestInjNeedsMkeps(unittest.TestCase):
    """(eps|a).a on "a": the left half matches nothing, so inj must build it.

    This is the case that shows why inj calls mkeps.

    Walk through it by hand. r = (eps|a).a and the string is "a".
    The derivative is

        (r\\a) = if nullable (eps|a) then (eps|a)\\a . a  +  a\\a
               = (empty . a) + eps

    because (eps|a)\\a = empty + eps. Only the right branch of that
    alternation can match the empty string, so mkeps gives Right Empty. That
    value says: "the a went into the second half of the concatenation, and the
    first half, (eps|a), matched nothing".

    Now inj has to turn Right Empty back into a value for the whole thing, and
    the first half of that value must be a value for (eps|a) that matches
    nothing. We do not have one lying around in the derivative value, because
    the derivative threw the first half away. So inj builds one: mkeps (eps|a),
    which is Left Empty. That is clause (7) of inj in the paper, and the
    Left (Empty) in the expected answer below is exactly it.
    """

    def test_epsilon_or_a_then_a_uses_mkeps_inside_inj(self):
        r = parse("(\u03b5|a)\u00b7a")
        self.assertEqual(
            lex(r, "a"),
            VSeq(VLeft(VEmpty()), VChar("a")),
        )

    def test_the_derivative_that_forces_it(self):
        # the same case, looking at the derivative itself
        r = parse("(\u03b5|a)\u00b7a")
        d = derivative(r, "a")
        self.assertTrue(nullable(d))
        self.assertTrue(isinstance(d, Alt))  # ...\a . a  +  a\a
        # the right branch is eps, so mkeps picks Right and injects nothing
        self.assertEqual(mkeps(d), VRight(VEmpty()))

    def test_epsilon_left_half_of_a_star(self):
        # (eps|a)* on "a": the star's first iteration is the a, and there is
        # nothing left over. The iteration value is Right (Char a).
        self.assertEqual(
            lex(parse("(\u03b5|a)*"), "a"),
            VStars((VRight(VChar("a")),)),
        )


class TestLongestMatch(unittest.TestCase):
    """POSIX takes the longest match, and the value records the split."""

    def test_alternation_takes_the_longer_branch(self):
        # (a|ab).c on "abc": the left branch a would leave "bc" for c, which
        # fails, so the only value takes the right branch ab.
        self.assertEqual(
            lex(parse("(a|ab)\u00b7c"), "abc"),
            VSeq(VRight(VSeq(VChar("a"), VChar("b"))), VChar("c")),
        )

    def test_star_iteration_is_as_long_as_possible(self):
        # (a|aa)* on "aa": one iteration matching "aa" beats two matching "a".
        self.assertEqual(
            lex(parse("(a|aa)*"), "aa"),
            VStars((VRight(VSeq(VChar("a"), VChar("a"))),)),
        )


class TestCharacterSets(unittest.TestCase):
    def test_set_matches_member(self):
        self.assertEqual(lex(parse("[abc]"), "b"), VChar("b"))

    def test_set_rejects_non_member(self):
        self.assertIsNone(lex(parse("[abc]"), "d"))

    def test_range(self):
        self.assertEqual(lex(parse("[a-c]+"), "abc"),
                         VSeq(VChar("a"), VStars((VChar("b"), VChar("c")))))

    def test_negated_set(self):
        self.assertEqual(lex(parse("[^0-9]"), "x"), VChar("x"))
        self.assertIsNone(lex(parse("[^0-9]"), "7"))

    def test_identifier_pattern(self):
        # a small piece of real lexer syntax: [a-z][a-z0-9]*
        r = parse("[a-z][a-z0-9]*")
        v = lex_checked(r, "abc123")
        self.assertEqual(flatten(v), "abc123")
        self.assertIsNone(lex(r, "1abc"))


class TestBoundedRepetition(unittest.TestCase):
    def test_exactly_n(self):
        self.assertEqual(lex(parse("a{2}"), "aa"), VStars((VChar("a"), VChar("a"))))
        self.assertIsNone(lex(parse("a{2}"), "a"))
        self.assertIsNone(lex(parse("a{2}"), "aaa"))

    def test_up_to_n(self):
        self.assertEqual(lex(parse("a{..2}"), ""), VStars(()))
        self.assertEqual(lex(parse("a{..2}"), "aa"), VStars((VChar("a"), VChar("a"))))
        self.assertIsNone(lex(parse("a{..2}"), "aaa"))

    def test_from_n(self):
        self.assertEqual(
            lex(parse("a{2,}"), "aaa"),
            VStars((VChar("a"), VChar("a"), VChar("a"))),
        )
        self.assertIsNone(lex(parse("a{2,}"), "a"))

    def test_between_n_and_m(self):
        self.assertEqual(
            lex(parse("a{1,3}"), "aa"), VStars((VChar("a"), VChar("a")))
        )
        self.assertIsNone(lex(parse("a{1,3}"), "aaaa"))

    def test_zero_repetitions_is_epsilon(self):
        self.assertEqual(lex(parse("a{0}"), ""), VStars(()))


class TestSugar(unittest.TestCase):
    """+ and ? are rewritten by the parser into the paper's core syntax."""

    def test_plus_is_one_or_more(self):
        self.assertEqual(parse("a+"), Cat(Chr("a"), Star(Chr("a"))))
        self.assertEqual(
            lex(parse("a+"), "aaa"),
            VSeq(VChar("a"), VStars((VChar("a"), VChar("a")))),
        )

    def test_question_is_optional(self):
        self.assertEqual(parse("a?"), Alt(Chr("a"), Eps()))
        self.assertEqual(lex(parse("a?"), ""), VRight(VEmpty()))
        self.assertEqual(lex(parse("a?"), "a"), VLeft(VChar("a")))


class TestEmptySet(unittest.TestCase):
    def test_empty_set_matches_nothing(self):
        self.assertIsNone(lex(parse("\u2205"), ""))
        self.assertIsNone(lex(parse("\u2205"), "a"))
        self.assertIsNone(match(parse("\u2205"), ""))
        self.assertFalse(accepts(parse("\u2205"), ""))


class TestSelfCheck(unittest.TestCase):
    """Every successful value must flatten back to the input string."""

    CASES = [
        ("a", "a"),
        ("a*", ""),
        ("a*", "aaaa"),
        ("a|a", "a"),
        ("(\u03b5|a)\u00b7a", "a"),
        ("(a|ab)\u00b7c", "abc"),
        ("(a|aa)*", "aa"),
        ("[a-c]+", "abc"),
        ("[^a-c]*", ""),
        ("a{2,4}", "aaa"),
        ("(a|b)*(a|b)", "abba"),
        ("(ab|a)(b|b)", "ab"),
    ]

    def test_every_value_flattens_to_the_input(self):
        for pattern, text in self.CASES:
            with self.subTest(pattern=pattern, text=text):
                v = lex_checked(parse(pattern), text)
                self.assertIsNotNone(v)
                self.assertEqual(flatten(v), text)

    def test_rejected_strings_have_no_value(self):
        for pattern, text in [("a", "b"), ("a{2}", "a"), ("\u2205", "a")]:
            with self.subTest(pattern=pattern, text=text):
                self.assertIsNone(lex_checked(parse(pattern), text))


class TestParser(unittest.TestCase):
    def test_precedence(self):
        # a|bc  is  a | (b.c), not (a|b).c
        self.assertEqual(parse("a|bc"), Alt(Chr("a"), Cat(Chr("b"), Chr("c"))))

    def test_star_binds_tighter_than_concatenation(self):
        self.assertEqual(parse("ab*"), Cat(Chr("a"), Star(Chr("b"))))

    def test_parens(self):
        self.assertEqual(parse("(a|b)*"), Star(Alt(Chr("a"), Chr("b"))))

    def test_show_round_trips(self):
        for pattern in ["a", "a*", "a|b\u00b7c", "(a|b)\u00b7c", "[a-c]{2,3}",
                        "\u2205|\u03b5", "(a\u00b7b)*|c", "a{2,}", "[^ab]"]:
            with self.subTest(pattern=pattern):
                r = parse(pattern)
                self.assertEqual(parse(show(r)), r)

    def test_escapes(self):
        self.assertEqual(parse("\\*"), Chr("*"))
        self.assertEqual(lex(parse("\\*"), "*"), VChar("*"))
        self.assertEqual(lex(parse("\\("), "("), VChar("("))

    def test_derivative_by_string(self):
        # Derivatives are not simplified (see PLAN.md), so r\ab for abc is not
        # literally the regex c. What matters is that it behaves like c.
        d = derivative_string(parse("abc"), "ab")
        self.assertTrue(nullable(derivative(d, "c")))
        self.assertFalse(nullable(derivative(d, "x")))
        # abc parses left-associatively as (a.b).c, so the value nests the
        # same way: Seq (Seq a b) c
        self.assertEqual(lex_checked(parse("abc"), "abc"),
                         VSeq(VSeq(VChar("a"), VChar("b")), VChar("c")))


class TestLoopMatchesRecursion(unittest.TestCase):
    """The loop in lex() must agree with the paper's recursive clauses."""

    def test_the_loop_agrees_with_the_recursive_version(self):
        rng = random.Random(99)
        for _ in range(100):
            r = random_regex(rng)
            for s in ["", "a", "b", "ab", "aab", "aba", "bbb"]:
                with self.subTest(regex=show(r), text=s):
                    self.assertEqual(lex(r, s), lex_recursive(r, s))


class TestAgainstPythonRe(unittest.TestCase):
    """Random small regexes: our yes/no answer must agree with Python's re.

    Python's re is not a POSIX matcher, so it cannot check *which* value we
    produce. But it can check whether a match exists at all, and that is
    exactly what nullable + derivative decide. The value side is covered by
    lex_checked, which asserts the value flattens to the input on every call.
    """

    def to_python_re(self, r):
        """Translate a regex to an equivalent Python re pattern string."""
        if isinstance(r, Empty):
            return "(?!)"  # matches nothing
        if isinstance(r, Eps):
            return ""
        if isinstance(r, Chr):
            return re.escape(r.c)
        if isinstance(r, Charset):
            body = "".join(re.escape(c) for c in sorted(r.chars))
            return "[" + ("^" if r.negated else "") + body + "]"
        if isinstance(r, Cat):
            return self.to_python_re(r.left) + self.to_python_re(r.right)
        if isinstance(r, Alt):
            left = self.to_python_re(r.left)
            right = self.to_python_re(r.right)
            return "(?:" + left + "|" + right + ")"
        if isinstance(r, Star):
            return "(?:" + self.to_python_re(r.inner) + ")*"
        if isinstance(r, Rep):
            inner = "(?:" + self.to_python_re(r.inner) + ")"
            if r.high is None:
                return inner + "{" + str(r.low) + ",}"
            return inner + "{" + str(r.low) + "," + str(r.high) + "}"
        raise TypeError(r)

    def test_random_agreement(self):
        rng = random.Random(311)  # fixed seed, so failures reproduce
        strings = ["", "a", "b", "aa", "ab", "ba", "bb", "aaa", "aab", "abab"]
        checked = 0
        for _ in range(200):
            r = random_regex(rng)
            expected_pattern = re.compile(self.to_python_re(r))
            for s in strings:
                with self.subTest(regex=show(r), text=s):
                    ours = lex_checked(r, s)  # also runs the flatten check
                    theirs = expected_pattern.fullmatch(s) is not None
                    self.assertEqual(ours is not None, theirs)
                    checked += 1
        self.assertEqual(checked, 2000)


if __name__ == "__main__":
    unittest.main()
