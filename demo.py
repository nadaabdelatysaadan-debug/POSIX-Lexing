"""
A short guided tour of posix_lexer.py, plus a tiny REPL.

    python3 demo.py                 the guided tour (this is the output to show)
    python3 demo.py 'a{2,3}' 'aaa'  one pattern and one string
    python3 demo.py -i              type patterns and strings yourself
"""

import sys

from posix_lexer import (
    derivative,
    flatten,
    lex_checked,
    mkeps,
    nullable,
    parse,
    show,
    show_value,
)


def rule(title):
    print()
    print(title)
    print("-" * len(title))


def tour():
    print("POSIX lexing with derivatives - a short tour")
    print("Urban, 'POSIX Lexing with Derivatives of Regular Expressions', JAR 2023")

    rule("1. Regexes and how they print")
    for pattern in ["a", "ab", "a|b", "a*", "(a|b)*", "[a-c]", "a{2,3}", "a+"]:
        r = parse(pattern)
        print(f"  {pattern:<10} parses to   {show(r)}")

    rule("2. The derivative, one character at a time")
    r = parse("(\u03b5|a)\u00b7a")
    print(f"  r      = {show(r)}")
    for c in "a":
        d = derivative(r, c)
        print(f"  r\\{c}   = {show(d)}")
        print(f"           nullable? {nullable(d)}")
        print(f"           mkeps    = {show_value(mkeps(d))}")
    print()
    print("  Read that derivative again: it is an alternation, and only its right")
    print("  side (eps) can match the empty string. So the character a was eaten")
    print("  by the second half of the concatenation, and the first half matched")
    print("  nothing. mkeps says exactly that: Right Empty.")

    rule("3. Values: how the string was matched, not just yes or no")
    cases = [
        ("a", "a", "a literal"),
        ("a", "b", "a literal that fails"),
        ("a*", "", "a star on the empty string: zero iterations"),
        ("a|a", "a", "a tie between two equal branches"),
        ("(\u03b5|a)\u00b7a", "a", "eps on the left, a on the right"),
        ("(a|ab)\u00b7c", "abc", "the longer branch wins"),
        ("(a|aa)*", "aa", "one long iteration beats two short ones"),
    ]
    for pattern, text, note in cases:
        v = lex_checked(parse(pattern), text)
        shown = show_value(v) if v is not None else "None"
        print(f"  {pattern:<10} on {text!r:<6} {note}")
        print(f"       value: {shown}")

    rule("4. Why the a|a case comes back as Left")
    print("  a|a on 'a' gives Left (Char a), not Right. When both sides match, the")
    print("  value takes the left one. That is the POSIX priority rule, and it is")
    print("  decided in two places: mkeps prefers the left side of an alternation,")
    print("  and the derivative keeps both sides alive so the value can pick.")

    rule("5. Why inj needs mkeps")
    print("  (eps|a).a on 'a' gives Seq (Left (Empty)) (Char a).")
    print("  The Left (Empty) was not computed on the way down. The derivative threw")
    print("  the first half away, so on the way back up inj has to build a value for")
    print("  'the first half matched nothing' from scratch. That value is mkeps of")
    print("  (eps|a), which is Left Empty. That is clause 7 of inj in the paper.")

    rule("6. The self-check")
    print("  Every value above was produced with lex_checked, which asserts that the")
    print("  value flattens back to the input string. If derivative, mkeps and inj")
    print("  ever disagree, that check fails loudly instead of returning a wrong")
    print("  answer that looks fine.")

    rule("7. A tiny lexer-ish example")
    r = parse("[a-z][a-z0-9]*")
    for text in ["abc123", "x", "1abc"]:
        v = lex_checked(r, text)
        print(f"  {show(r):<20} on {text!r:<8} -> {show_value(v) if v else 'None'}")
    print()
    print("  The value splits the token into its first character and the rest:")
    print("  Seq (Char a) (Stars [...]) for abc123.")


def one_case(pattern, text):
    r = parse(pattern)
    print(f"regex    {pattern}      (prints as {show(r)})")
    print(f"input    {text!r}")
    d = r
    for c in text:
        d = derivative(d, c)
    shown_d = show(d)
    if len(shown_d) > 100:
        shown_d = shown_d[:97] + "..."
    print(f"derivative after all characters: {shown_d}")
    print(f"nullable: {nullable(d)}")
    v = lex_checked(r, text)
    if v is None:
        print("result   None (no match)")
    else:
        print(f"value    {show_value(v)}")
        print(f"flattens to {flatten(v)!r}")


def repl():
    print("Type a pattern and a string, one per line. Empty line to quit.")
    while True:
        try:
            pattern = input("pattern> ").strip()
        except EOFError:
            break
        if not pattern:
            break
        try:
            text = input("string > ")
        except EOFError:
            break
        try:
            one_case(pattern, text)
        except Exception as exc:  # show the error, keep the loop alive
            print(f"error: {exc}")
        print()


def main(argv):
    if len(argv) == 3:
        one_case(argv[1], argv[2])
    elif len(argv) == 2 and argv[1] == "-i":
        repl()
    else:
        tour()


if __name__ == "__main__":
    main(sys.argv)
