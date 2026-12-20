# eml_calculator.py — the three-key calculator

A calculator with **only three keys**. Every number it shows is produced by pressing them in some order:

| key | meaning |

| `1` | the number one |

| `eml(x, y)` | eˣ − ln y |

| `Ẑ(s, a)` | ζ(s, a) − 1/(s − 1), the regularised Hurwitz zeta. At s = 1 it equals −ψ(a) (digamma) |

Keys are pressed in  like an RPN calculator. \

ex.
1  1  eml     →  e^1 − ln 1 = e                    (3 presses)
1  1  Ẑ       →  Ẑ(1, 1) = −ψ(1) = γ (Euler)       (3 presses)


The calculator counts **key presses**: the cost of a number is the size of the tree of presses that makes it.

## Requirements

* Python 3.9+
* `mpmath` — `pip install mpmath`
* `tkinter` — only for the window. It is included with Python on Windows and macOS. On Debian/Ubuntu: `sudo apt install python3-tk`.
  Without it (or without a display, e.g. over ssh) the program falls back to the terminal calculator, and every command-line mode still works.

## Quick start

```bash
pip install mpmath
python eml_calculator.py            # opens the graphical calculator
```

## The graphical calculator

* **Keys:** click **1**, **eml**, **Ẑ**. Keyboard shortcuts: `1` = 1, `e` = eml, `z` = Ẑ, `Backspace` = undo, `Esc` = clear.
* **Display:** the keys pressed so far, the value of the top of the stack to the chosen number of digits, and how many presses that number cost.
* **Stack panel:** every number you are holding, top first, with its press count.
* **How was this built?** For the top number it shows
  * whether it is a known value (an integer, e, γ, π, ζ(3), Catalan's G, ln 2),
  * the full key sequence in RPN and the nested expression,
  * a tree where each line is one press and its value,
  * an explanation of the last action.
* **undo / clear / copy value**, and a **Digits** box (5–80). Internally it works with 10 extra guard digits.
* **Number box:** type `7`, `-3` or `1/4`. The number is *built from key presses* and pushed on the stack (|n| and the denominator ≤ 1,000,000).
* **Constant dropdown:** loads e, γ, π, ζ(3) or Catalan's G as a key-built tree with its true press count.
* **Derived keys** (ln, exp, −, +, ×, ÷, xʸ) are **not extra keys**. Pressing one builds the whole tree of `1`/`eml` presses behind it, so the press counter shows the real cost, for example `5 × 3` takes 197 presses. `ln` and `exp` use the top number. `− + × ÷ xʸ` use the top two (x, then y).

Errors (an operation needs more numbers on the stack, an undefined result, a bad number) are shown in red and leave the stack unchanged.

### Try this

| do this | you get |
|---|---|
| `1` `1` `eml` | e |
| `1` `1` `eml` `1` `eml` | eᵉ |
| `1` `1` `Ẑ` | γ = 0.5772156649… |
| Constant → π → load | π, built from Ẑ(1, ¼), Ẑ(1, 1) and arithmetic (317 presses) |

## Terminal modes

```bash
python eml_calculator.py repl                       # press keys one at a time in the terminal
python eml_calculator.py eval "eml(1, eml(1, 1))"   # evaluate a nested expression
python eml_calculator.py eval "1 1 Z"               # or an RPN key list ("Z" = Ẑ)
python eml_calculator.py find gamma                 # shortest key sequence for a constant
python eml_calculator.py find pi --max-size 11
python eml_calculator.py primitives                 # ln, −, +, ×, ÷, xʸ, sin, cos rebuilt from eml
python eml_calculator.py constants                  # e, γ, π, ζ(3), G vs mpmath's built-in values
python eml_calculator.py test                       # engine checks vs mpmath
python eml_calculator.py selftest                   # check the calculator's logic (no window)
python eml_calculator.py --dps 60 constants         # change precision for CLI commands
```

In `repl`: type `1`, `eml`, `Z` (or `1 1 eml`, or a whole expression like `eml(1, 1)`); `undo`, `clear`, `tree`, `digits N`, `help`, `quit`.

## Use it as a Python module

```python
import eml_calculator as ec

print(ec.eml(1, 1))                         # plain function: e
n = ec.parse_expr("eml(1, eml(1, 1))")      # build a tree of presses
print(n.value, n.size)                      # value and press count (5)
print(ec.zhat(1, 1))                        # Euler's gamma
```

## How it works

* **Ẑ:** `zhat(s, a)` returns `mpmath.zeta(s, a) − 1/(s−1)`. At s = 1 exactly it returns `−digamma(a)`. Very close to 1 it adds guard digits (about −log₁₀|s−1| + 5) so the nearly equal terms don't cancel away.
* **Primitives built from `1` and `eml` only:**
  * exp x = eml(x, 1)
  * ln x = eml(1, eml(eml(1, x), 1))
  * 0 = eml(1, exp e)
  * x − y = eml(ln x, exp y)
  * −y = eml(ln 0, exp y), using ln 0 = −∞
  * x + y = x − (−y)
  * x·y = exp(ln x + ln y), x/y = exp(ln x − ln y), xʸ = exp(y ln x)
  * sin, cos from e^{±ix}, with i = exp(ln(−1)/2)
* **Constants:**
  * e = eml(1, 1)
  * γ = Ẑ(1, 1)
  * π = 2·[Ẑ(1,¼) − Ẑ(1,1) − 3 ln 2], from Ẑ(1,¼) − Ẑ(1,1) = π/2 + 3 ln 2
  * ζ(3) = Ẑ(3, 1) + ½
  * G = [Ẑ(2,¼) − Ẑ(2,¾)] / 16
* **Constant finder:** breadth-first enumeration of key sequences by size (distinct values only, shortest tree kept), then a direct match, then a PSLQ relation `target = r₀ + r₁·v + r₂·ln 2`.
* **Reference:** the eml idea comes from "All elementary functions from a single binary operator", arXiv 2603.21852.

## Caveats

* **Zero and negation** need ln 0 = −∞. The `ZERO` and `LN0` nodes use the exact values 0 and −∞, because plain floating point would leave about 10⁻⁴⁰ of noise. The press count is not affected.
* **ln of a negative number** comes out as ln|x| ± iπ. The sign is set by rounding noise. sin/cos use it symmetrically, so their results are unaffected.
* **sin/cos** are built for 0 < x < π. Outside that range the principal-branch logarithm wraps.
* **×, ÷, xʸ** use logarithms, so they need positive real inputs. Otherwise the result can be complex, or an error is shown.
* **Costs grow fast.** Derived keys cost hundreds of presses each, and big integers cost more. Values are cached, so the program stays fast, but the press counter is a true tree count.
* **The brute-force finder** only reaches numbers made from `1` by short key sequences. π, ζ(3) and G are reported through the known-formula table, which includes the arithmetic they need and its true press counts.

## Checking the results

`python eml_calculator.py test` rebuilds every constant and primitive, compares each with mpmath's built-in value and lists the matching digits (pass = at least `dps − 8` digits). `python eml_calculator.py selftest` drives the same logic the window uses (key presses, derived keys, constants, undo) and compares against mpmath.

