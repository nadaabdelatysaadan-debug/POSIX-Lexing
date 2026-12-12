# POSIX Lexing with Derivatives of Regular Expressions

An implementation of the POSIX lexer from Christian Urban's paper, written in
plain Python with no third-party packages.

**Paper:** Christian Urban, "POSIX Lexing with Derivatives of Regular
Expressions", *Journal of Automated Reasoning* 67(3), 2023.

**DOI:** <https://doi.org/10.1007/s10817-023-09667-1>

## What this does

A regular expression matcher that does not just answer yes or no. For a pattern
and a string it returns a **value**: a record of *how* the pattern matched the
string - which side of an alternation was taken, where a concatenation was
split, how many times a star looped and what each loop matched.

The choices made while building that value are exactly the POSIX choices, so
the value is the POSIX match, not just some match. When two branches could both
match (`a|a` on `a`, or `(a|aa)*` on `aa`), the POSIX rules decide which one
wins, and the value shows the decision.

The method is Brzozowski derivatives:

1. Walk the string left to right, taking the derivative `r\c` at each character.
2. When the string runs out, test whether what is left can match the empty
   string (`nullable`).
3. If it can, build a value for that empty match with `mkeps`.
4. Walk back through the derivative steps putting the characters back into the
   value with `inj`.

## Files

| File | What it is |
|---|---|
| `posix_lexer.py` | The implementation: values, regular expressions, the parser, `nullable`, `derivative`, `mkeps`, `inj`, and `lex_checked`. |
| `test_posix_lexer.py` | 38 unit tests, including a randomised cross-check against Python's `re`. |
| `demo.py` | A guided tour of the algorithm, plus a small REPL. |
| `PLAN.txt` | The written walkthrough: definitions, examples, and what is deliberately left out. |

Every function in `posix_lexer.py` is named after the paper's function, and the
code carries the paper's clause numbers, so the two can be read side by side.

## Requirements

Python 3.8 or newer. Nothing to install - the standard library only.

## How to run

Run the tests:

```
python3 -m unittest test_posix_lexer -v
```

Run the guided tour:

```
python3 demo.py
```

Try one pattern and one string:

```
python3 demo.py 'a{2,3}' 'aaa'
```

Type patterns by hand:

```
python3 demo.py -i
```

## Sample output

Abridged from `python3 demo.py`:

```
1. Regexes and how they print
-----------------------------
  a          parses to   a
  ab         parses to   a·b
  a|b        parses to   a|b
  a*         parses to   a*
  (a|b)*     parses to   (a|b)*
  [a-c]      parses to   [a-c]
  a{2,3}     parses to   a{2,3}
  a+         parses to   a·a*

2. The derivative, one character at a time
------------------------------------------
  r      = (ε|a)·a
  r\a   = (∅|ε)·a|ε
           nullable? True
           mkeps    = Right (Empty)

  Read that derivative again: it is an alternation, and only its right
  side (eps) can match the empty string. So the character a was eaten
  by the second half of the concatenation, and the first half matched
  nothing. mkeps says exactly that: Right Empty.

3. Values: how the string was matched, not just yes or no
---------------------------------------------------------
  a          on 'a'    a literal
       value: Char a
  a          on 'b'    a literal that fails
       value: None
  a*         on ''     a star on the empty string: zero iterations
       value: Stars []
  a|a        on 'a'    a tie between two equal branches
       value: Left (Char a)
  (ε|a)·a    on 'a'    eps on the left, a on the right
       value: Seq (Left (Empty)) (Char a)
  (a|ab)·c   on 'abc'  the longer branch wins
       value: Seq (Right (Seq (Char a) (Char b))) (Char c)
  (a|aa)*    on 'aa'   one long iteration beats two short ones
       value: Stars [Right (Seq (Char a) (Char a))]

7. A tiny lexer-ish example
---------------------------
  [a-z]·[0-9a-z]*      on 'abc123' -> Seq (Char a) (Stars [Char b, Char c, Char 1, Char 2, Char 3])
  [a-z]·[0-9a-z]*      on 'x'      -> Seq (Char x) (Stars [])
  [a-z]·[0-9a-z]*      on '1abc'   -> None

  The value splits the token into its first character and the rest:
  Seq (Char a) (Stars [...]) for abc123.
```

And the tests:

```
Ran 38 tests in 0.037s

OK
```

## Supported syntax

| Syntax | Meaning |
|---|---|
| `a` | one character |
| `r1r2` or `r1·r2` | concatenation |
| `r1\|r2` | alternation |
| `r*` | zero or more |
| `r+` | one or more (rewritten to `r·r*` when parsed) |
| `r?` | optional (rewritten to `r\|ε` when parsed) |
| `[a-c]`, `[a-z0-9]` | character set |
| `r{n}`, `r{n,}`, `r{..m}`, `r{n,m}` | bounded repetition |
| `( )` | grouping |
| `\` | escape, for example `\.` for a literal dot |

`ε` matches only the empty string, and `∅` matches nothing.

## Tests

`test_posix_lexer.py` covers:

- `nullable`, `derivative`, `mkeps` and `inj` on their own cases
- all four bounded repetitions, including the rejections
- `+` and `?`, the empty set, and the parser (precedence, parentheses,
  escapes, print/parse round trip)
- a self-check on a dozen pattern/string pairs: every value must flatten back
  to the input string
- a randomised cross-check of 200 small random regexes against 10 strings each,
  comparing the yes/no answer with Python's `re`. `re` is not a POSIX matcher,
  so it cannot check which value we produce, but it is an independent check of
  `nullable` and `derivative`. Every one of those 2000 calls also runs the
  flatten check.

The flatten check is what makes the values trustworthy: if a value does not
flatten back to the input string, the test fails loudly instead of returning a
wrong answer that looks fine.

## Differences from the paper

- **No simplification of derivatives.** Section 5 of the paper gives
  simplification rules such as `0 + r => r`, `0 · r => 0` and `r + r => r`, and
  then explains why they cannot be applied on their own: simplifying a
  derivative and then computing a value gives a value for the *simplified*
  regex, not the original one. The paper's fix is that simplification has to
  return a rectification function alongside the simplified regex, and that
  function repairs the value afterwards. This implementation does not simplify
  at all, so the shapes always match and no rectification is needed. It is
  correct but slower on long inputs than the optimised version in the paper.
- **No records** (`l : r` pairs), so this matches whole strings rather than
  running a token-level lexer over a stream. Records are section 6 of the
  paper.
- **No wildcard `.`.** "Any character" needs a declared alphabet to know what
  "any" means, so a dot in a pattern means concatenation here. Write `\.` for
  a literal dot.
- **`+` and `?` are parser rewrites** to `r·r*` and `r|ε`. They are handled
  once, at parse time, and never touch derivatives or values.
- **Character sets are explicit.** An alphabet is whatever characters appear in
  the pattern and the string.

## Why it is worth reading the value and not just the answer

A matcher that only says "matched" hides every decision it made. `(a|ab)·c` on
`abc` could have matched `a` on the left and `bc` on the right, or `ab` on the
left and `c` on the right; only one of those is the POSIX match. Returning the
value makes the decision visible and checkable, and it is the reason the
algorithm can be tested at all beyond yes/no.
