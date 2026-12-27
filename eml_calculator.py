#!/usr/bin/env python3
"""
eml_calculator.py -- a calculator with only three keys   (single, standalone file)
=============================================================================

Keys
----
    1            the number one
    eml(x, y)    = e**x - ln(y)
    Z(s, a)      = zeta(s, a) - 1/(s - 1)       (regularised Hurwitz zeta, "Z-hat")
                   at s = 1 its value is -psi(a)  (digamma), the limit of the above.

Every number the calculator can show comes from pressing these keys in some order.
A "program" is a key sequence in reverse-Polish (RPN) order, e.g.

    1 1 eml          -> eml(1, 1) = e                    (3 presses)
    1 1 Z            -> Z(1, 1)   = gamma (Euler)        (3 presses)

Run it
------
    python eml_calculator.py                  # graphical calculator (default)
    python eml_calculator.py gui              # same
    python eml_calculator.py repl             # interactive terminal calculator
    python eml_calculator.py eval "eml(1, eml(1, 1))"      # one expression
    python eml_calculator.py eval "1 1 Z"                  # or RPN key list
    python eml_calculator.py find gamma       # shortest key sequence for a constant
    python eml_calculator.py primitives       # ln, -, +, *, /, ^, sin, cos from eml
    python eml_calculator.py constants        # e, gamma, pi, zeta(3), Catalan vs mpmath
    python eml_calculator.py test             # engine checks vs mpmath built-ins
    python eml_calculator.py selftest         # checks of the calculator's logic (no window)

Needs: mpmath (pip install mpmath).  The window also needs tkinter
(bundled with Python on Windows/macOS; Linux: sudo apt install python3-tk).

Contents
--------
 1. Core engine ........ eml(), zhat()  (mpmath, 40+ digits)
 2. Expression trees ... Node, parse_expr(), parse_rpn(), press counts
 3. Primitives ......... ln, exp, -, +, *, /, ^, sin, cos built from eml ONLY
 4. Constants .......... e, gamma, pi, zeta(3), Catalan as key-built trees
 5. Constant finder .... shortest-key-sequence search (+ PSLQ relations)
 6. Checks ............. compare against mpmath's built-ins, count matching digits
 7. Terminal tools ..... repl() and the command-line interface
 8. Graphical calculator Engine (state/logic, no GUI) + App (tkinter window)

Reference for the eml idea: "All elementary functions from a single binary
operator", arXiv 2603.21852.

Conventions / caveats (honest list)
-----------------------------------
* Extended reals: the construction of 0 and negation needs ln(0) = -inf, and
  exp(-inf) = 0.  Node ZERO / LN0 therefore carry an *exact* value (0, -inf)
  instead of the ~1e-40 rounding noise that e - ln(e**e) gives numerically.
  The press count is still the true count; only evaluation is "snapped".
  (`verify_zero_noise()` shows the un-snapped noise.)
* Branch of ln: for a negative number, ln built from eml equals ln|x| +/- i*pi;
  the sign is decided by rounding noise (e**(e - i*pi) = -e**e with a tiny
  imaginary part of either sign).  So the node I_UNIT below is +i or -i; sin/cos
  use it symmetrically, so they come out right either way.  sin/cos are built
  for 0 < x < pi (the exp(-ix) step goes through ln(exp(.)), which wraps
  outside that range).
* mul/div/pow need positive real inputs for the ln-based construction.
"""
from __future__ import annotations

import argparse
import sys
import time
from fractions import Fraction

import mpmath as mp

try:                                           # the window is optional (CLI works without)
    import tkinter as tk
    from tkinter import ttk, font as tkfont
except ImportError:                            # pragma: no cover
    tk = None

sys.setrecursionlimit(20000)

DPS = 40                      # default working precision (digits)
mp.mp.dps = DPS


# =============================================================================
# 1. CORE ENGINE
# =============================================================================
def eml(x, y):
    """eml(x, y) = e**x - ln(y).   Works for real, complex, +-inf."""
    return mp.exp(x) - mp.log(y)


def zhat(s, a):
    """Regularised Hurwitz zeta  Z(s, a) = zeta(s, a) - 1/(s - 1).

    * s == 1 exactly  : the pole cancels, limit is -psi(a) (digamma).
    * s close to 1    : zeta(s,a) and 1/(s-1) are both huge and nearly equal, so
                        we add guard digits ~ -log10|s-1| before subtracting.
    * otherwise       : direct formula.
    """
    s = mp.mpmathify(s)
    a = mp.mpmathify(a)
    d = abs(s - 1)
    if d == 0:
        try:
            return -mp.digamma(a)
        except (ValueError, ZeroDivisionError):      # pole of psi (a = 0,-1,-2..)
            return mp.nan
    extra = 0
    if d < 1:
        extra = int(-mp.log10(d)) + 5
    with mp.workdps(mp.mp.dps + extra):
        val = mp.zeta(s, a) - 1 / (s - 1)
    return +val                                       # round back to working precision


# =============================================================================
# 2. EXPRESSION TREES  (one node == one key press)
# =============================================================================
class Node:
    """A node in a key-press tree.

    op   : "1"   leaf, the key 1
           "eml" two children (x, y)
           "Z"   two children (s, a)
    size : number of key presses needed to type this tree in RPN
           (a shared sub-tree is counted every time it is used, because the
            calculator has no memory -- you must re-type it).
    """
    __slots__ = ("op", "kids", "size", "_val", "_dps", "_override", "label")

    def __init__(self, op, kids=(), override=None, label=None):
        self.op = op
        self.kids = tuple(kids)
        self.size = 1 + sum(k.size for k in self.kids)
        self._val = None
        self._dps = None                # precision the cached value was computed at
        self._override = override       # exact value for ZERO / LN0 (see module doc)
        self.label = label

    # -- evaluation ------------------------------------------------------
    @property
    def value(self):
        # cache is only valid for the precision it was computed at
        if self._val is None or self._dps != mp.mp.dps:
            self._dps = mp.mp.dps
            self._val = None
            if self._override is not None:
                self._val = self._override
            elif self.op == "1":
                self._val = mp.mpf(1)
            elif self.op == "eml":
                self._val = eml(self.kids[0].value, self.kids[1].value)
            elif self.op == "Z":
                self._val = zhat(self.kids[0].value, self.kids[1].value)
            else:                                      # pragma: no cover
                raise ValueError(self.op)
        return self._val

    def raw_value(self):
        """Evaluate with NO exact-zero/-inf snapping (pure floating point)."""
        memo = {}

        def go(n):
            if id(n) in memo:
                return memo[id(n)]
            if n.op == "1":
                v = mp.mpf(1)
            elif n.op == "eml":
                v = eml(go(n.kids[0]), go(n.kids[1]))
            else:
                v = zhat(go(n.kids[0]), go(n.kids[1]))
            memo[id(n)] = v
            return v
        return go(self)

    # -- presentation ----------------------------------------------------
    def __str__(self):
        return expr_str(self)

    def depth(self):
        return 1 + max((k.depth() for k in self.kids), default=0)


def expr_str(node, limit=300):
    """Infix text such as eml(1, eml(1, 1)).  Truncated with an ellipsis."""
    out, budget = [], [limit]

    def go(n):
        if budget[0] <= 0:
            return
        if n.op == "1":
            out.append("1"); budget[0] -= 1
            return
        name = "eml" if n.op == "eml" else "Z"
        out.append(name + "("); budget[0] -= len(name) + 1
        go(n.kids[0]); out.append(", "); budget[0] -= 2
        go(n.kids[1]); out.append(")"); budget[0] -= 1

    go(node)
    s = "".join(out)
    return s + " ..." if budget[0] <= 0 else s


def rpn_keys(node, limit=400):
    """The literal key sequence (postfix) to press, truncated for huge trees."""
    keys = []

    def go(n):
        if len(keys) > limit:
            return
        for k in n.kids:
            go(k)
        keys.append("1" if n.op == "1" else n.op)

    go(node)
    return keys[:limit] + (["..."] if len(keys) > limit else [])


def tree_lines(node, max_depth=6, indent=0):
    """Indented text tree for the 'how was this built' panel."""
    pad = "  " * indent
    v = mp.nstr(node.value, 12) if node.value is not None else "?"
    head = "1" if node.op == "1" else node.op
    lines = [f"{pad}{head}   = {v}   [{node.size} presses]"]
    if node.kids and indent < max_depth:
        for k in node.kids:
            lines += tree_lines(k, max_depth, indent + 1)
    elif node.kids:
        lines.append(f"{pad}  ... ({node.size - 1} more presses below)")
    return lines


def EML(x, y):
    return Node("eml", (x, y))


def ZH(s, a):
    return Node("Z", (s, a))


ONE = Node("1")


# --- parsing -----------------------------------------------------------------
def _tokens(text):
    text = text.replace("Ẑ", "Z").replace("ẑ", "Z")
    tok, cur = [], ""
    for ch in text:
        if ch in "(),":
            if cur:
                tok.append(cur); cur = ""
            tok.append(ch)
        elif ch.isspace():
            if cur:
                tok.append(cur); cur = ""
        else:
            cur += ch
    if cur:
        tok.append(cur)
    return tok


def parse_expr(text):
    """Parse e.g.  'eml(1, eml(1, 1))'  or  'Z(1, 1)'  into a Node."""
    tok = _tokens(text)
    pos = [0]

    def peek():
        return tok[pos[0]] if pos[0] < len(tok) else None

    def eat(expected=None):
        t = peek()
        if t is None or (expected and t != expected):
            raise ValueError(f"expected {expected!r}, got {t!r}")
        pos[0] += 1
        return t

    def expr():
        t = eat()
        if t == "1":
            return ONE
        name = t.lower()
        if name not in ("eml", "z", "zhat"):
            raise ValueError(f"unknown key {t!r} (use 1, eml, Z)")
        eat("(")
        a = expr()
        eat(",")
        b = expr()
        eat(")")
        return EML(a, b) if name == "eml" else ZH(a, b)

    n = expr()
    if peek() is not None:
        raise ValueError(f"unexpected trailing input {peek()!r}")
    return n


def push_key(stack, key):
    """Press one key on a stack machine.  Returns the new stack or raises."""
    key = key.replace("Ẑ", "Z")
    if key == "1":
        return stack + [ONE]
    if key in ("eml", "Z"):
        if len(stack) < 2:
            raise ValueError(f"key '{key}' needs two numbers on the stack")
        x, y = stack[-2], stack[-1]
        return stack[:-2] + [EML(x, y) if key == "eml" else ZH(x, y)]
    raise ValueError(f"unknown key {key!r}")


def parse_rpn(text):
    """Parse '1 1 eml' style key sequences. Returns the final stack (list of Nodes)."""
    stack = []
    for k in text.replace(",", " ").split():
        stack = push_key(stack, k)
    return stack


# =============================================================================
# 3. CALCULATOR PRIMITIVES  (built from ONE and EML only)
# =============================================================================
#   exp x     = eml(x, 1)
#   ln x      = eml(1, eml(eml(1, x), 1))
#                 eml(1,x) = e - ln x ;  eml(that,1) = e**e / x ;  eml(1,that) = ln x
#   0         = eml(1, exp(e))          = e - ln(e**e)
#   x - y     = eml(ln x, exp y)        = x - ln(e**y)
#   -y        = eml(ln 0, exp y)        = 0 - y       (ln 0 = -inf)
#   x + y     = x - (-y)
#   x * y     = exp(ln x + ln y)
#   x / y     = exp(ln x - ln y)
#   x ^ y     = exp(y * ln x)
#   sin, cos  = via e^{ix}, with i = exp(ln(-1)/2)

E = EML(ONE, ONE)                                  # e
ZERO = Node("eml", (ONE, EML(E, ONE)), override=mp.mpf(0), label="0")
EXP = lambda x: EML(x, ONE)                        # noqa: E731


def LN(x):
    return EML(ONE, EML(EML(ONE, x), ONE))


LN0 = Node("eml", (ONE, EML(EML(ONE, ZERO), ONE)), override=mp.ninf, label="ln 0")


def SUB(x, y):
    return EML(LN(x), EXP(y))


def NEG(y):
    return EML(LN0, EXP(y))


def ADD(x, y):
    return SUB(x, NEG(y))


def MUL(x, y):
    return EXP(ADD(LN(x), LN(y)))


def DIV(x, y):
    return EXP(SUB(LN(x), LN(y)))


def POW(x, y):
    return EXP(MUL(y, LN(x)))


_num_cache = {}


def num(n):
    """Integer n built from the keys (binary doubling with ADD)."""
    n = int(n)
    if n in _num_cache:
        return _num_cache[n]
    if n == 0:
        r = ZERO
    elif n == 1:
        r = ONE
    elif n < 0:
        r = NEG(num(-n))
    else:
        h = num(n // 2)
        r = ADD(h, h)
        if n % 2:
            r = ADD(r, ONE)
    _num_cache[n] = r
    return r


def rational(p, q=1):
    """p/q built from the keys."""
    f = Fraction(p, q)
    if f.denominator == 1:
        return num(f.numerator)
    r = DIV(num(abs(f.numerator)), num(f.denominator))
    return r if f > 0 else NEG(r)


# i = exp( ln(-1) / 2 ).  (Through eml, ln(-1) is +i*pi or -i*pi depending on
# rounding noise, so this node is +i or -i; sin and cos are insensitive to that,
# because the unit appears symmetrically in both.)
I_UNIT = EXP(MUL(LN(NEG(ONE)), rational(1, 2)))


def SIN(x):
    ix = MUL(I_UNIT, x)
    e1, e2 = EXP(ix), EXP(NEG(ix))
    return DIV(SUB(e1, e2), MUL(num(2), I_UNIT))


def COS(x):
    ix = MUL(I_UNIT, x)
    e1, e2 = EXP(ix), EXP(NEG(ix))
    return DIV(ADD(e1, e2), num(2))


def real_part(v, tol=None):
    """Drop a tiny imaginary part left over from complex intermediates."""
    v = mp.mpmathify(v)
    if isinstance(v, mp.mpc):
        tol = tol or mp.mpf(10) ** (-(mp.mp.dps - 8))
        if abs(v.imag) < tol * max(1, abs(v.real)):
            return v.real
    return v


# Table used by the CLI/app: (label, builder, reference function, test points)
PRIMITIVES = [
    ("exp x",  lambda x: EXP(x),            lambda x: mp.exp(x),          ["1/2", "2", "3"]),
    ("ln x",   lambda x: LN(x),             lambda x: mp.log(x),          ["2", "10", "1/3"]),
]
BINARY_PRIMITIVES = [
    ("x - y",  SUB, lambda x, y: x - y, [("5", "3"), ("2", "7"), ("1/2", "1/3")]),
    ("x + y",  ADD, lambda x, y: x + y, [("5", "3"), ("2", "7"), ("1/2", "1/3")]),
    ("x * y",  MUL, lambda x, y: x * y, [("5", "3"), ("2", "7"), ("1/2", "1/3")]),
    ("x / y",  DIV, lambda x, y: x / y, [("5", "3"), ("2", "7"), ("1/2", "1/3")]),
    ("x ^ y",  POW, lambda x, y: x ** y, [("5", "3"), ("2", "7"), ("1/2", "3")]),
]
TRIG_PRIMITIVES = [
    ("sin x", SIN, mp.sin, ["1/2", "1", "2", "3"]),
    ("cos x", COS, mp.cos, ["1/2", "1", "2", "3"]),
]


def _q(s):
    return Fraction(s)


def primitive_report():
    """Rebuild each primitive from 1/eml and compare to mpmath. Returns row dicts."""
    rows = []
    for name, build, ref, pts in PRIMITIVES + TRIG_PRIMITIVES:
        for p in pts:
            f = _q(p)
            node = build(rational(f.numerator, f.denominator))
            val = real_part(node.value)
            exact = ref(mp.mpf(f.numerator) / f.denominator)
            rows.append(dict(op=name, args=p, value=val, reference=exact,
                             digits=matching_digits(val, exact), presses=node.size,
                             node=node))
    for name, build, ref, pts in BINARY_PRIMITIVES:
        for p, q in pts:
            fp, fq = _q(p), _q(q)
            node = build(rational(fp.numerator, fp.denominator),
                         rational(fq.numerator, fq.denominator))
            val = real_part(node.value)
            exact = ref(mp.mpf(fp.numerator) / fp.denominator,
                        mp.mpf(fq.numerator) / fq.denominator)
            rows.append(dict(op=name, args=f"{p}, {q}", value=val, reference=exact,
                             digits=matching_digits(val, exact), presses=node.size,
                             node=node))
    return rows


def primitive_formulas():
    """Human-readable recipes (the 'calculator primitives' table)."""
    return [
        ("e",       "eml(1, 1)",                               "e - ln 1 = e"),
        ("exp x",   "eml(x, 1)",                               "e^x - ln 1"),
        ("ln x",    "eml(1, eml(eml(1, x), 1))",               "eml(1,x)=e-ln x ; eml(.,1)=e^e/x ; eml(1,.)=ln x"),
        ("0",       "eml(1, exp(e))",                          "e - ln(e^e) = 0"),
        ("x - y",   "eml(ln x, exp y)",                        "e^(ln x) - ln(e^y) = x - y"),
        ("-y",      "eml(ln 0, exp y)",                        "0 - y, using ln 0 = -inf"),
        ("x + y",   "x - (-y)",                                "subtract a negative"),
        ("x * y",   "exp(ln x + ln y)",                        "log-add-exp"),
        ("x / y",   "exp(ln x - ln y)",                        ""),
        ("x ^ y",   "exp(y * ln x)",                           ""),
        ("i",       "exp(ln(-1) / 2)",                         "ln(-1) = +/- i*pi (sign set by rounding noise)"),
        ("sin x",   "(e^(ix) - e^(-ix)) / (2i)",               "valid for 0 < x < pi (principal branch)"),
        ("cos x",   "(e^(ix) + e^(-ix)) / 2",                  "valid for 0 < x < pi"),
    ]


def verify_zero_noise():
    """Show the floating-point noise that exact-zero snapping hides."""
    return mp.nstr(ZERO.raw_value(), 5)


# =============================================================================
# 4. CONSTANTS  (key-built trees, using the identities from the brief)
# =============================================================================
def build_constants():
    """name -> (Node, mpmath reference, formula text)."""
    q14, q34 = rational(1, 4), rational(3, 4)
    two = num(2)
    three = num(3)
    gamma_ = ZH(ONE, ONE)                                            # Z(1,1) = gamma

    # pi/2 + 3 ln 2 = Z(1,1/4) - Z(1,1)  ->  pi = 2*( that - 3 ln 2 )
    diff = SUB(ZH(ONE, q14), ZH(ONE, ONE))
    pi_node = MUL(two, SUB(diff, MUL(three, LN(two))))

    zeta3 = ADD(ZH(three, ONE), rational(1, 2))                      # Z(3,1) + 1/2
    catalan = DIV(SUB(ZH(two, q14), ZH(two, q34)), num(16))          # [Z(2,1/4)-Z(2,3/4)]/16

    return {
        "e":        (E,       lambda: mp.e,        "eml(1, 1)"),
        "gamma":    (gamma_,  lambda: mp.euler,    "Z(1, 1)"),
        "pi":       (pi_node, lambda: mp.pi,       "2*[ Z(1,1/4) - Z(1,1) - 3 ln 2 ]"),
        "zeta(3)":  (zeta3,   lambda: mp.zeta(3),  "Z(3, 1) + 1/2"),
        "Catalan":  (catalan, lambda: mp.catalan,  "[Z(2,1/4) - Z(2,3/4)] / 16"),
    }


# =============================================================================
# 5. CONSTANT FINDER
# =============================================================================
def _key(v, digits=22):
    return mp.nstr(v, digits)


def enumerate_keys(max_size=9, max_per_level=40000, dps=30):
    """All DISTINCT real values reachable with <= max_size presses (shortest tree
    per value).  Returns {size: [Node, ...]}.  Only odd sizes exist (every binary
    key consumes two numbers and gives one)."""
    old = mp.mp.dps
    mp.mp.dps = dps
    try:
        levels = {1: [ONE]}
        seen = {_key(mp.mpf(1)): ONE}
        for n in range(3, max_size + 1, 2):
            level = []
            for i in range(1, n - 1, 2):
                j = n - 1 - i
                for x in levels.get(i, []):
                    xv = x.value
                    for y in levels.get(j, []):
                        yv = y.value
                        for op in ("eml", "Z"):
                            if len(level) >= max_per_level:
                                break
                            # domain: second argument must be a positive real
                            if yv <= 0:
                                continue
                            try:
                                v = eml(xv, yv) if op == "eml" else zhat(xv, yv)
                            except Exception:
                                continue
                            if isinstance(v, mp.mpc) or not mp.isfinite(v) or abs(v) > 1e60:
                                continue
                            k = _key(v)
                            if k in seen:
                                continue
                            node = Node(op, (x, y))
                            node._val, node._dps = v, mp.mp.dps
                            seen[k] = node
                            level.append(node)
            levels[n] = level
        return levels
    finally:
        mp.mp.dps = old


TARGETS = {
    "e": lambda: mp.e, "gamma": lambda: mp.euler, "pi": lambda: mp.pi,
    "zeta(3)": lambda: mp.zeta(3), "catalan": lambda: mp.catalan,
    "ln2": lambda: mp.ln(2), "sqrt2": lambda: mp.sqrt(2), "phi": lambda: mp.phi,
}


def find_constant(target, max_size=9, relations=True, tol_digits=20, verbose=False):
    """Search short key sequences for `target`.

    1. direct hit: a tree whose value equals the target to `tol_digits` digits.
    2. relation hit (if relations=True): a tree v with  T = r0 + r1*v + r2*ln2
       (small integer/rational coefficients, found with PSLQ).  This is how
       e.g. pi shows up:  Z(1,1/4) - Z(1,1) = pi/2 + 3 ln 2.

    Returns dict(kind, node, size, relation) or None.  Shortest first.
    """
    if isinstance(target, str):
        key = target.lower().replace(" ", "")
        if key not in TARGETS:
            raise ValueError(f"unknown target {target!r}; choose from {sorted(TARGETS)}")
        T = TARGETS[key]()
    else:
        T = mp.mpmathify(target)

    old = mp.mp.dps
    mp.mp.dps = 30
    try:
        levels = enumerate_keys(max_size)
        tol = mp.mpf(10) ** (-tol_digits)
        ln2 = mp.ln(2)
        for n in sorted(levels):
            for node in levels[n]:
                v = node.value
                if abs(v - T) < tol * max(1, abs(T)):
                    return dict(kind="direct", node=node, size=n, relation=None)
            if relations:
                for node in levels[n]:
                    v = node.value
                    if abs(v) < 1e-12 or abs(v - 1) < 1e-12:
                        continue
                    rel = mp.pslq([T, v, 1, ln2], maxcoeff=50, maxsteps=2000,
                                  tol=mp.mpf(10) ** (-(tol_digits + 1)))
                    if rel and rel[0] != 0 and rel[1] != 0:
                        c0, c1, c2, c3 = rel
                        txt = (f"{-Fraction(c1, c0)} * v  +  {-Fraction(c2, c0)}  +  "
                               f"{-Fraction(c3, c0)} * ln2     (v = {expr_str(node, 120)})")
                        return dict(kind="relation", node=node, size=n, relation=txt)
        return None
    finally:
        mp.mp.dps = old


# =============================================================================
# 6. CHECKS
# =============================================================================
def matching_digits(a, b):
    """How many significant digits of a agree with b (0 if different magnitude)."""
    a, b = mp.mpmathify(a), mp.mpmathify(b)
    if isinstance(a, mp.mpc):
        a = real_part(a)
        if isinstance(a, mp.mpc):
            return 0
    if a == b:
        return mp.mp.dps
    if b == 0:
        return max(0, int(-mp.log10(abs(a))))
    rel = abs(a - b) / abs(b)
    return max(0, int(-mp.log10(rel)))


def common_prefix(a, b, digits=None):
    """The leading decimal digits shared by a and b (as a string)."""
    digits = digits or mp.mp.dps
    sa, sb = mp.nstr(a, digits, strip_zeros=False), mp.nstr(b, digits, strip_zeros=False)
    out = ""
    for ca, cb in zip(sa, sb):
        if ca != cb:
            break
        out += ca
    return out


# Press counts and expressions as PUBLISHED (not counted from a tree built here).
PAPER = """e|3|T10|eml(1, 1)
0|7|T10|eml(1, exp(e))
-1|17|T10|ln(1) - 1
2|19|T10|1 - (-1)
1/2|31|T10|1/2
i|67|T10|exp(ln(-1)/2)
ln2|25|T10|ln(2)
sqrt2|61|T10|sqrt(2)
sqrt3|71|T10|sqrt(3)
phi|127|T10|(1 + sqrt(5))/2
pi|97|T10|sqrt(-(ln(-1))**2)
pi/2|119|T10|pi/2
1/pi|81|T10|1/pi
e^pi|99|T10|exp(pi)
sqrt(pi)|123|T10|sqrt(pi)
1/e|19|FYP|1/e
e^(1/e)|21|FYP|e**(1/e)
e^(-e)|25|FYP|e**(-e)
DuBois|125|FYP|(e**2 - 7)/2
ln3|35|FYP|ln(3)
ln10|81|FYP|ln(10)
log10(2)|121|FYP|ln(2)/ln(10)
Cantor|75|FYP|ln(2)/ln(3)
Koch|95|FYP|ln(4)/ln(3)
Sierpinski|75|FYP|ln(3)/ln(2)
sqrt5|97|FYP|sqrt(5)
cbrt2|71|FYP|cbrt(2)
2^(1/12)|125|FYP|2**(mpf(1)/12)
silver|77|FYP|1 + sqrt(2)
Lieb|113|FYP|(mpf(4)/3)**(mpf(3)/2)
honeycomb|109|FYP|sqrt(2 + sqrt(2))
2^sqrt2|103|FYP|2**sqrt(2)
parabolic|123|FYP|sqrt(2) + ln(1 + sqrt(2))
2pi|105|FYP|2*pi
pi/4|143|FYP|pi/4
2/pi|123|FYP|2/pi
sqrt(2pi)|139|FYP|sqrt(2*pi)
zeta(2)|145|FYP|pi**2/6
6/pi^2|145|FYP|6/pi**2
zeta(4)|281|FYP|pi**4/90
i^i|129|FYP|exp(-pi/2)
pi/sqrt18|189|FYP|pi/sqrt(18)
pi/sqrt12|187|FYP|pi/sqrt(12)
Reuleaux|203|FYP|(pi - sqrt(3))/2
Krivine|207|FYP|pi/(2*ln(1 + sqrt(2)))
Khinchin-Levy|197|FYP|pi**2/(12*ln(2))
Levy|199|FYP|exp(pi**2/(12*ln(2)))
Lochs|267|FYP|6*ln(2)*ln(10)/pi**2
Ramanujan|299|FYP|exp(pi*sqrt(163))
gamma|3|FYP|Z(1, 1)
e^gamma|5|FYP|exp(Z(1, 1))
e^-gamma|21|FYP|exp(-Z(1, 1))
zeta(1/2)|31|FYP|Z(mpf(1)/2, 1) - 2
zeta(3/2)|57|FYP|Z(mpf(3)/2, 1) + 2
zeta(3)|47|FYP|Z(3, 1) + mpf(1)/2
1/zeta(3)|63|FYP|1/(Z(3, 1) + mpf(1)/2)
zeta(5)|87|FYP|Z(5, 1) + mpf(1)/4
zeta(7)|101|FYP|Z(7, 1) + mpf(1)/6
Catalan|173|FYP|(Z(2, mpf(1)/4) - Z(2, mpf(3)/4))/16
dimer|253|FYP|(Z(2, mpf(1)/4) - Z(2, mpf(3)/4))/(16*pi)
Gieseking|225|FYP|(Z(2, mpf(1)/3) - Z(2, mpf(2)/3))/sqrt(48)
figure8|209|FYP|(Z(2, mpf(1)/3) - Z(2, mpf(2)/3))/sqrt(12)
Landau|195|FYP|(Z(2, 1) + 1)*(Z(3, 1) + mpf(1)/2)*945/pi**6"""
_SRC = {"T10": "Odrzywolek Table 10", "FYP": "FYP Table 6.2"}


def constants_report(dps=DPS):
    mp.mp.dps = dps
    env = {k: getattr(mp, k) for k in ("e", "pi", "ln", "exp", "sqrt", "cbrt", "mpf")}
    env.update(Z=zhat, eml=eml)
    rows = []
    for line in PAPER.split("\n"):
        name, presses, src, formula = line.split("|")
        with mp.workdps(dps + 15):
            val = real_part(eval(formula.replace("(1)", "(mpf(1))").replace("1/2", "mpf(1)/2")
                                 .replace("eml(1, 1)", "eml(mpf(1), 1)"), env))
        val = mp.chop(+val)
        rows.append(dict(name=name, formula=formula, value=val, presses=int(presses),
                         source=_SRC[src], reference=val, digits=dps, prefix=mp.nstr(val, dps)))
    return rows


def run_tests(min_digits=None):
    """Return (n_passed, n_failed, text)."""
    min_digits = min_digits or (mp.mp.dps - 8)
    lines, ok, bad = [], 0, 0

    def rec(label, digits, extra=""):
        nonlocal ok, bad
        good = digits >= min_digits
        ok, bad = ok + good, bad + (not good)
        lines.append(f"  [{'PASS' if good else 'FAIL'}] {label:<34} {digits:>3} digits {extra}")

    lines.append(f"Precision: {mp.mp.dps} digits, pass = at least {min_digits} matching digits")
    lines.append("\nZ-hat special cases:")
    rec("Z(1,1) = gamma", matching_digits(zhat(1, 1), mp.euler))
    rec("Z(1,a) = -psi(a), a=0.3", matching_digits(zhat(1, mp.mpf("0.3")), -mp.digamma(mp.mpf("0.3"))))
    eps = mp.mpf(10) ** -30
    rec("Z(1+1e-30, 1) -> gamma", matching_digits(zhat(1 + eps, 1), mp.euler), "(near-pole guard digits)")
    rec("Z(2,1) = pi^2/6 - 1", matching_digits(zhat(2, 1), mp.pi ** 2 / 6 - 1))
    rec("Z(1,1/4)-Z(1,1) = pi/2+3ln2",
        matching_digits(zhat(1, mp.mpf(1) / 4) - zhat(1, 1), mp.pi / 2 + 3 * mp.log(2)))

    lines.append("\nPrimitives rebuilt from eml only:")
    for r in primitive_report():
        rec(f"{r['op']}  ({r['args']})", r["digits"], f"({r['presses']} presses)")
    lines.append(f"\nUn-snapped e - ln(e^e) noise: {verify_zero_noise()}  (hence the exact-0 convention)")
    lines.append(f"\n{ok} passed, {bad} failed")
    return ok, bad, "\n".join(lines)


# =============================================================================
# 7. CLI
# =============================================================================
def _fmt(v, digits=35):
    v = real_part(v)
    return mp.nstr(v, digits)


REPL_HELP = """\
Press keys one at a time (space-separated is fine: "1 1 eml"):
  1            push the number one
  eml          pop y, pop x, push e^x - ln(y)
  Z            pop a, pop s, push Z(s, a) = zeta(s, a) - 1/(s-1)   (also: zhat)
  eml(1, 1)    or type a whole nested expression, it is pushed as one number
Other commands:
  undo         remove the last press        clear   empty the stack
  tree         show how the top number was built
  digits N     digits to display (default 30)
  help         this text                    quit    leave (also Ctrl-D)
"""


def repl(digits=30):
    """Interactive key-press calculator. `stack` holds Nodes; each key is a press."""
    stack, history = [], []              # history: stack snapshots for undo
    print("Three-key calculator.  Keys: 1, eml, Z.   Type 'help' for commands.")

    def show():
        if not stack:
            print("  (stack empty -- press 1)")
            return
        for i, n in enumerate(reversed(stack)):
            tag = "top" if i == 0 else f"#{i + 1} "
            print(f"  {tag}: {mp.nstr(real_part(n.value), digits):<{digits + 6}} "
                  f"[{n.size} presses]  {expr_str(n, 70)}")
        print(f"  total presses on stack: {sum(n.size for n in stack)}")

    while True:
        try:
            line = input("eml> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not line:
            continue
        low = line.lower()
        if low in ("quit", "exit", "q"):
            return
        if low == "help":
            print(REPL_HELP); continue
        if low == "clear":
            history.append(stack); stack = []; show(); continue
        if low == "undo":
            if history:
                stack = history.pop()
            show(); continue
        if low == "tree":
            if stack:
                print("\n".join(tree_lines(stack[-1], max_depth=6)))
            else:
                print("  (stack empty)")
            continue
        if low.startswith("digits"):
            try:
                digits = max(1, min(int(line.split()[1]), mp.mp.dps))
            except (IndexError, ValueError):
                print(f"  usage: digits N   (1..{mp.mp.dps}; raise with --dps)")
            continue
        try:
            new = list(stack)
            if "(" in line:                        # a full nested expression
                new.append(parse_expr(line))
            else:                                  # one or more keys
                for k in line.replace(",", " ").split():
                    new = push_key(new, "Z" if k.lower() in ("z", "zhat") else k)
        except ValueError as e:
            print(f"  error: {e}")
            continue
        except Exception as e:                     # math domain trouble, e.g. log(0)
            print(f"  math error: {e}")
            continue
        history.append(stack)
        stack = new
        show()




# =============================================================================
# 8. GRAPHICAL CALCULATOR  (tkinter window; the Engine class has no GUI code)
# =============================================================================
# =============================================================================
# GUI CALCULATOR: Engine (no tkinter) + App (tkinter window)
# =============================================================================
UNARY = {"ln": LN, "exp": EXP}
BINARY = {"-": SUB, "+": ADD, "*": MUL, "/": DIV, "^": POW}
# derived key -> row name in primitive_formulas()
RECIPE_NAME = {"ln": "ln x", "exp": "exp x", "-": "x - y", "+": "x + y",
               "*": "x * y", "/": "x / y", "^": "x ^ y"}
MAX_INT = 10 ** 6                              # limit for the "Number" box


class Engine:
    """Calculator state: a stack of expression trees (Node) and the key log."""

    def __init__(self, digits=30):
        self.keys = []            # labels of everything pressed, for the display
        self.stack = []           # list[Node]; stack[-1] is the top
        self.history = []         # snapshots for undo
        self.last_info = ""       # sentence about the last action
        self.last_derived = None  # name of the last derived key, if any
        self.set_digits(digits)

    # -- precision -------------------------------------------------------
    def set_digits(self, n):
        """Digits shown.  Work with 10 guard digits so the shown ones are right."""
        self.digits = max(5, min(int(n), 80))
        mp.mp.dps = self.digits + 10

    # -- helpers ---------------------------------------------------------
    @property
    def top(self):
        return self.stack[-1] if self.stack else None

    def total_presses(self):
        return sum(n.size for n in self.stack)

    def fmt(self, node):
        return mp.nstr(real_part(node.value), self.digits)

    def _commit(self, new_stack, label, info, derived=None):
        """Accept new_stack if its top evaluates; otherwise leave everything alone.
        Returns (ok, message)."""
        try:
            v = new_stack[-1].value
            if mp.isnan(v):
                raise ArithmeticError("the result is undefined (NaN)")
            if not mp.isfinite(v):
                raise ArithmeticError("the result is infinite")
        except Exception as exc:                       # math domain errors etc.
            return False, f"Can't do that: {exc or type(exc).__name__}"
        self.history.append((self.keys[:], self.stack[:], self.last_info, self.last_derived))
        self.keys.append(label)
        self.stack = new_stack
        self.last_info = info
        self.last_derived = derived
        return True, ""

    # -- the three real keys --------------------------------------------
    def press(self, key):
        """key in {'1', 'eml', 'Z'}."""
        try:
            new = push_key(self.stack, key)
        except ValueError as exc:
            return False, str(exc)
        top = new[-1]
        if key == "1":
            info = "pushed the number 1"
        elif key == "eml":
            x, y = top.kids
            info = (f"eml(x, y) = e^x - ln y  with x = {mp.nstr(real_part(x.value), 12)}, "
                    f"y = {mp.nstr(real_part(y.value), 12)}")
        else:
            s, a = top.kids
            if real_part(s.value) == 1:
                info = "s = 1 is the pole of zeta, so Z(1, a) = -psi(a) (digamma)"
            else:
                info = "Z(s, a) = zeta(s, a) - 1/(s - 1)"
        return self._commit(new, key, info)

    # -- derived keys ----------------------------------------------------
    def derived(self, name):
        """ln, exp (one number) or - + * / ^ (two numbers), rebuilt from eml."""
        if name in UNARY:
            if len(self.stack) < 1:
                return False, f"'{name}' needs one number on the stack"
            before = self.stack[-1].size
            node = UNARY[name](self.stack[-1])
            new = self.stack[:-1] + [node]
        elif name in BINARY:
            if len(self.stack) < 2:
                return False, f"'{name}' needs two numbers on the stack"
            before = self.stack[-1].size + self.stack[-2].size
            node = BINARY[name](self.stack[-2], self.stack[-1])
            new = self.stack[:-2] + [node]
        else:
            return False, f"unknown key {name!r}"
        info = (f"'{name}' is not a key: it is rebuilt from eml presses "
                f"({before} presses in, {node.size} presses out)")
        return self._commit(new, f"[{name}]", info, derived=name)

    def push_number(self, text):
        """Integer or fraction typed in the Number box, built from the keys."""
        try:
            f = Fraction(text.strip())
        except (ValueError, ZeroDivisionError):
            return False, "type an integer or a fraction like 7, -3 or 1/4"
        if abs(f.numerator) > MAX_INT or f.denominator > MAX_INT:
            return False, f"keep numbers within +/-{MAX_INT}"
        node = rational(f.numerator, f.denominator)
        info = f"built {f} from key presses ({node.size} presses)"
        return self._commit(self.stack + [node], f"[{f}]", info)

    def constant_names(self):
        return list(build_constants())

    def load_constant(self, name):
        node, _ref, formula = build_constants()[name]
        pub = {r["name"]: r["presses"] for r in constants_report(mp.mp.dps)}.get(name)
        info = f"{name} = {formula}  (published: {pub} presses; this loaded tree uses {node.size})"
        return self._commit(self.stack + [node], f"[{name}]", info)

    # -- undo / clear ----------------------------------------------------
    def undo(self):
        if self.history:
            self.keys, self.stack, self.last_info, self.last_derived = self.history.pop()

    def clear(self):
        self.history.append((self.keys[:], self.stack[:], self.last_info, self.last_derived))
        self.keys, self.stack, self.last_info, self.last_derived = [], [], "", None

    # -- explanations for the "how was this built" panel ----------------
    def identify(self, node):
        """Name the value if it is an integer or a famous constant."""
        v = real_part(node.value)
        if isinstance(v, mp.mpc):
            return None
        tol = mp.mpf(10) ** -(self.digits)
        n = mp.nint(v) if hasattr(mp, "nint") else round(v)
        if abs(v - n) < tol * max(1, abs(v)):
            return f"the integer {int(n)}"
        known = [("e", mp.e), ("Euler's gamma", mp.euler), ("pi", mp.pi),
                 ("zeta(3)", mp.zeta(3)), ("Catalan's G", mp.catalan), ("ln 2", mp.log(2))]
        for name, ref in known:
            if abs(v - ref) < tol * max(1, abs(ref)):
                return name
        return None

    def explain(self):
        """Text for the 'how was this built' panel (about the top of the stack)."""
        top = self.top
        if top is None:
            return ("Nothing yet.\n\nPress 1 to push a one, then 1 again, then eml:\n"
                    "   1  1  eml   ->   e^1 - ln 1 = e")
        out = []
        who = self.identify(top)
        if who:
            out.append(f"This value is {who}.\n")
        out.append(f"Key presses for this number: {top.size}")
        if self.last_info:
            out.append(f"Last action: {self.last_info}")
        if self.last_derived:
            rows = {name: (recipe, why) for name, recipe, why in primitive_formulas()}
            recipe, why = rows.get(RECIPE_NAME[self.last_derived], ("", ""))
            out.append(f"Recipe: {RECIPE_NAME[self.last_derived]} = {recipe}"
                       + (f"   ({why})" if why else ""))
        out.append("")
        out.append("Key sequence (RPN):")
        out.append("  " + " ".join(rpn_keys(top, 120)).replace("Z", "Ẑ"))
        out.append("")
        out.append("Expression:")
        out.append("  " + expr_str(top, 300).replace("Z(", "Ẑ("))
        out.append("")
        out.append("Tree (each line = one press, with its value):")
        out += ["  " + ln.replace("Z   =", "Ẑ   =") for ln in tree_lines(top, max_depth=4)]
        return "\n".join(out)


# =============================================================================
# GUI
# =============================================================================
BG, PANEL, LCD_BG, LCD_FG, LCD_DIM = "#1b1f2e", "#252a3d", "#0d1017", "#7dffb4", "#4f9c78"
KEY_ONE, KEY_EML, KEY_Z = "#3b82f6", "#f59e0b", "#a855f7"
KEY_UTIL, KEY_DERIVED, TEXT, ERR = "#3a4160", "#313853", "#e6e9f2", "#ff7b7b"


def _lighten(hex_color, amount=0.18):
    """Mix a #rrggbb colour toward white (used for the hover effect)."""
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    r, g, b = (int(c + (255 - c) * amount) for c in (r, g, b))
    return f"#{r:02x}{g:02x}{b:02x}"


if tk is not None:

    class KeyButton(tk.Label):
        """A clickable key.  tk.Label (not tk.Button) so colours work on every OS."""

        def __init__(self, parent, text, command, bg, fg="#ffffff", font=None, padx=14, pady=10):
            super().__init__(parent, text=text, bg=bg, fg=fg, font=font,
                             padx=padx, pady=pady, cursor="hand2")
            self._bg, self._hover, self._cmd = bg, _lighten(bg), command
            self.bind("<Enter>", lambda _e: self.config(bg=self._hover))
            self.bind("<Leave>", lambda _e: self.config(bg=self._bg))
            self.bind("<ButtonPress-1>", lambda _e: self.config(bg=_lighten(self._bg, 0.35)))
            self.bind("<ButtonRelease-1>", self._release)

        def _release(self, event):
            self.config(bg=self._hover)
            if 0 <= event.x < self.winfo_width() and 0 <= event.y < self.winfo_height():
                self._cmd()


    class App:
        def __init__(self, root):
            self.root = root
            self.eng = Engine()
            root.title("Three-key calculator  ·  1   eml   Ẑ")
            root.configure(bg=BG)
            root.geometry("1040x760")
            root.minsize(900, 680)

            fams = set(tkfont.families(root))
            mono = next((f for f in ("Menlo", "Consolas", "DejaVu Sans Mono", "Courier New")
                         if f in fams), "TkFixedFont")
            sans = next((f for f in ("Segoe UI", "Helvetica Neue", "Helvetica", "DejaVu Sans")
                         if f in fams), "TkDefaultFont")
            self.f_mono = (mono, 13)
            self.f_lcd = (mono, 19, "bold")
            self.f_key = (sans, 26, "bold")
            self.f_small = (sans, 11)
            self.f_label = (sans, 11, "bold")

            root.columnconfigure(0, weight=3, uniform="c")
            root.columnconfigure(1, weight=2, uniform="c")
            root.rowconfigure(0, weight=1)
            left = tk.Frame(root, bg=BG)
            right = tk.Frame(root, bg=BG)
            left.grid(row=0, column=0, sticky="nsew", padx=(16, 8), pady=16)
            right.grid(row=0, column=1, sticky="nsew", padx=(8, 16), pady=16)
            left.columnconfigure(0, weight=1)
            right.columnconfigure(0, weight=1)
            right.rowconfigure(3, weight=1)

            self._build_left(left)
            self._build_right(right)
            self._bind_keyboard()
            self.refresh()

        # ---- left column: display + keys --------------------------------
        def _build_left(self, p):
            lcd = tk.Frame(p, bg=LCD_BG, padx=14, pady=10, highlightthickness=1,
                           highlightbackground="#2e3550")
            lcd.grid(row=0, column=0, sticky="ew")
            lcd.columnconfigure(0, weight=1)
            tk.Label(lcd, text="KEYS PRESSED", bg=LCD_BG, fg=LCD_DIM, font=(self.f_small[0], 9),
                     anchor="w").grid(row=0, column=0, sticky="ew")
            self.lbl_keys = tk.Label(lcd, bg=LCD_BG, fg=LCD_FG, font=self.f_mono, anchor="w",
                                     justify="left", wraplength=560)
            self.lbl_keys.grid(row=1, column=0, sticky="ew")
            tk.Label(lcd, text="VALUE (top of stack)", bg=LCD_BG, fg=LCD_DIM,
                     font=(self.f_small[0], 9), anchor="w").grid(row=2, column=0, sticky="ew",
                                                                  pady=(8, 0))
            self.lbl_value = tk.Label(lcd, bg=LCD_BG, fg=LCD_FG, font=self.f_lcd, anchor="e",
                                      justify="right", wraplength=560)
            self.lbl_value.grid(row=3, column=0, sticky="ew")
            self.lbl_meta = tk.Label(lcd, bg=LCD_BG, fg=LCD_DIM, font=self.f_small, anchor="e")
            self.lbl_meta.grid(row=4, column=0, sticky="ew")

            self.lbl_msg = tk.Label(p, bg=BG, fg=ERR, font=self.f_small, anchor="w",
                                    wraplength=560, justify="left")
            self.lbl_msg.grid(row=1, column=0, sticky="ew", pady=(6, 2))

            keys = tk.Frame(p, bg=BG)
            keys.grid(row=2, column=0, sticky="ew", pady=(4, 8))
            for c in range(3):
                keys.columnconfigure(c, weight=1, uniform="k")
            for c, (txt, key, col) in enumerate((("1", "1", KEY_ONE),
                                                  ("eml", "eml", KEY_EML),
                                                  ("Ẑ", "Z", KEY_Z))):
                KeyButton(keys, txt, lambda k=key: self.do(self.eng.press(k)), col,
                          font=self.f_key, pady=22).grid(row=0, column=c, sticky="nsew",
                                                         padx=5, pady=5)
            tk.Label(keys, text="e^x − ln y", bg=BG, fg=KEY_EML, font=self.f_small).grid(row=1, column=1)
            tk.Label(keys, text="ζ(s,a) − 1/(s−1)", bg=BG, fg=KEY_Z, font=self.f_small).grid(row=1, column=2)
            tk.Label(keys, text="the number one", bg=BG, fg=KEY_ONE, font=self.f_small).grid(row=1, column=0)

            util = tk.Frame(p, bg=BG)
            util.grid(row=3, column=0, sticky="ew")
            for c in range(3):
                util.columnconfigure(c, weight=1, uniform="u")
            for c, (txt, cmd) in enumerate((("⌫  undo", self.on_undo), ("clear", self.on_clear),
                                            ("copy value", self.on_copy))):
                KeyButton(util, txt, cmd, KEY_UTIL, font=self.f_small, pady=7).grid(
                    row=0, column=c, sticky="nsew", padx=5, pady=3)

            opts = tk.Frame(p, bg=PANEL, padx=10, pady=8)
            opts.grid(row=4, column=0, sticky="ew", pady=(12, 0))
            opts.columnconfigure(3, weight=1)
            tk.Label(opts, text="Digits", bg=PANEL, fg=TEXT, font=self.f_label).grid(row=0, column=0, sticky="w")
            self.var_digits = tk.StringVar(value=str(self.eng.digits))
            sp = ttk.Spinbox(opts, from_=5, to=80, width=4, textvariable=self.var_digits,
                             command=self.on_digits)
            sp.grid(row=0, column=1, padx=(6, 18))
            sp.bind("<Return>", lambda _e: self.on_digits())
            sp.bind("<FocusOut>", lambda _e: self.on_digits())

            tk.Label(opts, text="Number", bg=PANEL, fg=TEXT, font=self.f_label).grid(row=0, column=2, sticky="e")
            self.var_num = tk.StringVar()
            ent = ttk.Entry(opts, textvariable=self.var_num, width=10)
            ent.grid(row=0, column=3, sticky="w", padx=(6, 4))
            ent.bind("<Return>", lambda _e: self.on_number())
            KeyButton(opts, "push", self.on_number, KEY_UTIL, font=self.f_small, padx=10, pady=3
                      ).grid(row=0, column=4, padx=(0, 4))
            tk.Label(opts, text="7 or 1/4: built from key presses", bg=PANEL, fg=LCD_DIM,
                     font=(self.f_small[0], 9)).grid(row=1, column=2, columnspan=3, sticky="w")

            tk.Label(opts, text="Constant", bg=PANEL, fg=TEXT, font=self.f_label).grid(row=2, column=0,
                                                                                       sticky="w", pady=(8, 0))
            self.var_const = tk.StringVar(value=self.eng.constant_names()[0])
            cb = ttk.Combobox(opts, textvariable=self.var_const, values=self.eng.constant_names(),
                              state="readonly", width=10)
            cb.grid(row=2, column=1, columnspan=2, sticky="w", padx=(6, 0), pady=(8, 0))
            KeyButton(opts, "load", self.on_constant, KEY_UTIL, font=self.f_small, padx=10, pady=3
                      ).grid(row=2, column=3, sticky="w", padx=6, pady=(8, 0))

            der = tk.LabelFrame(p, text=" Derived keys: not extra keys, rebuilt from 1 / eml / Ẑ ",
                                bg=BG, fg=TEXT, font=self.f_small, padx=8, pady=8,
                                highlightthickness=0, bd=1, relief="groove")
            der.grid(row=5, column=0, sticky="ew", pady=(12, 0))
            names = ("ln", "exp", "-", "+", "*", "/", "^")
            shown = ("ln", "exp", "−", "+", "×", "÷", "xʸ")
            for c, (name, txt) in enumerate(zip(names, shown)):
                der.columnconfigure(c, weight=1, uniform="d")
                KeyButton(der, txt, lambda n=name: self.do(self.eng.derived(n)), KEY_DERIVED,
                          font=(self.f_small[0], 14), pady=6).grid(row=0, column=c, sticky="nsew", padx=3)
            tk.Label(der, text="ln/exp use the top number; − + × ÷ xʸ use the top two (x then y).",
                     bg=BG, fg=LCD_DIM, font=(self.f_small[0], 9)).grid(row=1, column=0, columnspan=7,
                                                                       pady=(6, 0))
            tk.Label(p, text="Keyboard:  1 = 1    e = eml    z = Ẑ    Backspace = undo    Esc = clear",
                     bg=BG, fg=LCD_DIM, font=(self.f_small[0], 9)).grid(row=6, column=0, sticky="w",
                                                                         pady=(10, 0))

        # ---- right column: stack + explanation --------------------------
        def _build_right(self, p):
            tk.Label(p, text="Stack (top first)", bg=BG, fg=TEXT, font=self.f_label,
                     anchor="w").grid(row=0, column=0, sticky="ew")
            self.txt_stack = tk.Text(p, height=8, bg=PANEL, fg=TEXT, font=(self.f_mono[0], 11),
                                     relief="flat", wrap="none", padx=8, pady=6, state="disabled")
            self.txt_stack.grid(row=1, column=0, sticky="ew", pady=(4, 12))
            tk.Label(p, text="How was this built?", bg=BG, fg=TEXT, font=self.f_label,
                     anchor="w").grid(row=2, column=0, sticky="ew")
            box = tk.Frame(p, bg=BG)
            box.grid(row=3, column=0, sticky="nsew", pady=(4, 0))
            box.rowconfigure(0, weight=1)
            box.columnconfigure(0, weight=1)
            self.txt_how = tk.Text(box, bg=PANEL, fg=TEXT, font=(self.f_mono[0], 11), relief="flat",
                                   wrap="word", padx=8, pady=6, state="disabled")
            sb = ttk.Scrollbar(box, command=self.txt_how.yview)
            self.txt_how.configure(yscrollcommand=sb.set)
            self.txt_how.grid(row=0, column=0, sticky="nsew")
            sb.grid(row=0, column=1, sticky="ns")

        # ---- keyboard ---------------------------------------------------
        def _bind_keyboard(self):
            def on_key(event):
                if isinstance(self.root.focus_get(), (tk.Entry, ttk.Entry, ttk.Spinbox, ttk.Combobox)):
                    return
                ch, sym = event.char, event.keysym
                if ch == "1":
                    self.do(self.eng.press("1"))
                elif ch.lower() == "e":
                    self.do(self.eng.press("eml"))
                elif ch.lower() == "z":
                    self.do(self.eng.press("Z"))
                elif sym in ("BackSpace", "Delete"):
                    self.on_undo()
                elif sym == "Escape":
                    self.on_clear()
            self.root.bind("<Key>", on_key)

        # ---- actions ----------------------------------------------------
        def do(self, result):
            ok, msg = result
            self.lbl_msg.config(text="" if ok else msg)
            self.refresh()

        def on_undo(self):
            self.eng.undo(); self.do((True, ""))

        def on_clear(self):
            self.eng.clear(); self.do((True, ""))

        def on_number(self):
            ok, msg = self.eng.push_number(self.var_num.get())
            if ok:
                self.var_num.set("")
            self.do((ok, msg))

        def on_constant(self):
            self.do(self.eng.load_constant(self.var_const.get()))

        def on_digits(self):
            try:
                self.eng.set_digits(int(self.var_digits.get()))
            except ValueError:
                pass
            self.var_digits.set(str(self.eng.digits))
            self.do((True, ""))

        def on_copy(self):
            if self.eng.top is not None:
                self.root.clipboard_clear()
                self.root.clipboard_append(self.eng.fmt(self.eng.top))
                self.lbl_msg.config(text="")
                self.lbl_meta.config(text="copied to clipboard")

        # ---- redraw -----------------------------------------------------
        def refresh(self):
            e = self.eng
            self.lbl_keys.config(text=(" ".join(e.keys).replace("Z", "Ẑ")) or "press 1 to begin")
            if e.top is None:
                self.lbl_value.config(text="0 numbers on the stack")
                self.lbl_meta.config(text="")
            else:
                self.lbl_value.config(text=e.fmt(e.top))
                self.lbl_meta.config(
                    text=f"{e.top.size} presses for this number   ·   "
                         f"stack depth {len(e.stack)}")
            self._set_text(self.txt_stack, "\n".join(
                f"{'top' if i == 0 else f'#{i + 1:<2}'}  {e.fmt(n):<{e.digits + 2}.{e.digits + 2}}  "
                f"[{n.size}]" for i, n in enumerate(reversed(e.stack[-8:]))) or "(empty)")
            self._set_text(self.txt_how, e.explain())

        @staticmethod
        def _set_text(widget, text):
            widget.config(state="normal")
            widget.delete("1.0", "end")
            widget.insert("1.0", text)
            widget.config(state="disabled")


# =============================================================================
# SELF-TEST (headless) and entry point
# =============================================================================
def selftest(digits=30):
    """Drive the Engine like a user would and compare with mpmath's built-in values."""
    eng = Engine(digits)
    need = digits - 2
    fails = []

    def check(label, node, ref, presses=None):
        d = matching_digits(node.value, ref)
        good = d >= need and (presses is None or node.size == presses)
        print(f"  [{'PASS' if good else 'FAIL'}] {label:<28} {d:>3} digits, {node.size} presses")
        if not good:
            fails.append(label)

    def run(keys):
        eng.clear()
        for k in keys.split():
            ok, msg = eng.press(k)
            assert ok, msg
        return eng.top

    print(f"Engine self-test ({digits} digits shown)")
    check("1 1 eml  = e", run("1 1 eml"), mp.e, presses=3)
    check("1 1 Z    = gamma", run("1 1 Z"), mp.euler, presses=3)
    check("1 1 eml 1 eml = e^e", run("1 1 eml 1 eml"), mp.exp(mp.e), presses=5)

    eng.clear()
    ok, msg = eng.press("eml")                      # needs two numbers
    print(f"  [{'PASS' if (not ok and not eng.stack) else 'FAIL'}] eml on empty stack refused: {msg}")
    if ok or eng.stack:
        fails.append("empty-stack guard")

    def derived(a, b, op, ref):
        eng.clear()
        eng.push_number(a)
        eng.push_number(b)
        ok, msg = eng.derived(op)
        assert ok, msg
        check(f"{a} {op} {b}", eng.top, ref)

    third = mp.mpf(1) / 3
    derived("5", "3", "-", mp.mpf(2))
    derived("5", "3", "+", mp.mpf(8))
    derived("5", "3", "*", mp.mpf(15))
    derived("5", "3", "/", mp.mpf(5) / 3)
    derived("2", "7", "^", mp.mpf(128))
    derived("1/2", "1/3", "+", mp.mpf(1) / 2 + third)
    eng.clear(); eng.push_number("7"); eng.derived("ln")
    check("ln 7", eng.top, mp.log(7))

    for name in eng.constant_names():
        eng.clear()
        ok, msg = eng.load_constant(name)
        assert ok, msg
        ref = build_constants()[name][1]()
        check(f"constant {name}", eng.top, ref)

    eng.clear(); eng.press("1"); eng.press("1"); eng.undo()
    good = len(eng.stack) == 1
    print(f"  [{'PASS' if good else 'FAIL'}] undo")
    if not good:
        fails.append("undo")
    print("\nALL PASSED" if not fails else f"\nFAILED: {', '.join(fails)}")
    return 1 if fails else 0


def launch_gui():
    """Open the calculator window (falls back to the terminal if that is impossible)."""
    if tk is None:
        print("tkinter is not installed, so no window; starting the terminal calculator.\n"
              "(Linux: sudo apt install python3-tk)\n")
        repl()
        return
    try:
        root = tk.Tk()
    except tk.TclError as exc:                     # e.g. no display (ssh, headless server)
        print(f"Cannot open a window ({exc}); starting the terminal calculator.\n")
        repl()
        return
    App(root)
    root.mainloop()


# =============================================================================
# 9. ENTRY POINT
# =============================================================================
def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Three-key EML calculator (keys: 1, eml, Z).  No command = open the window.")
    ap.add_argument("--dps", type=int, default=DPS, help="working precision in digits (CLI commands)")
    sub = ap.add_subparsers(dest="cmd")            # no subcommand -> graphical calculator

    sub.add_parser("gui", help="graphical calculator (default)")
    sub.add_parser("repl", help="interactive terminal: press 1 / eml / Z one key at a time")
    sub.add_parser("selftest", help="check the calculator's logic against mpmath (no window)")

    p = sub.add_parser("eval", help='evaluate "eml(1, eml(1, 1))" or an RPN key list "1 1 eml"')
    p.add_argument("expr")
    p.add_argument("--digits", type=int, default=35)

    p = sub.add_parser("find", help="shortest key sequence for a constant")
    p.add_argument("target", help="/".join(sorted(TARGETS)) + " or a number")
    p.add_argument("--max-size", type=int, default=9, help="max key presses (odd)")
    p.add_argument("--no-relations", action="store_true")

    sub.add_parser("primitives", help="rebuild ln, -, +, *, /, ^, sin, cos from eml")
    sub.add_parser("constants", help="build e, gamma, pi, zeta(3), Catalan; compare to mpmath")
    sub.add_parser("test", help="run all checks")

    a = ap.parse_args(argv)
    mp.mp.dps = a.dps

    if a.cmd in (None, "gui"):
        launch_gui()

    elif a.cmd == "repl":
        repl()

    elif a.cmd == "selftest":
        sys.exit(selftest())

    elif a.cmd == "eval":
        try:
            nodes = parse_rpn(a.expr) if "(" not in a.expr else [parse_expr(a.expr)]
        except ValueError as e:
            sys.exit(f"error: {e}")
        for n in nodes:
            print(f"expression : {expr_str(n)}")
            print(f"value      : {_fmt(n.value, a.digits)}")
            print(f"key presses: {n.size}")
            print(f"keys (RPN) : {' '.join(rpn_keys(n, 60))}")

    elif a.cmd == "find":
        try:
            t = float(a.target) if a.target.replace('.', '', 1).replace('-', '', 1).isdigit() else a.target
            t0 = time.time()
            res = find_constant(t, a.max_size, relations=not a.no_relations)
        except ValueError as e:
            sys.exit(f"error: {e}")
        if not res:
            print(f"nothing within {a.max_size} presses (try --max-size 11 or 13).")
        else:
            n = res["node"]
            print(f"{res['kind']} match with {res['size']} presses  ({time.time() - t0:.1f}s)")
            print(f"  expression : {expr_str(n)}")
            print(f"  keys (RPN) : {' '.join(rpn_keys(n))}")
            print(f"  value      : {_fmt(n.value, 25)}")
            if res["relation"]:
                print(f"  target     = {res['relation']}")

    elif a.cmd == "primitives":
        print(f"{'primitive':<8} {'recipe (eml only)':<30} meaning")
        for name, recipe, why in primitive_formulas():
            print(f"{name:<8} {recipe:<30} {why}")
        print()
        for r in primitive_report():
            print(f"{r['op']:<6} ({r['args']:<8}) = {_fmt(r['value'], 25):<30} "
                  f"{r['digits']:>3} digits ok, {r['presses']} presses")

    elif a.cmd == "constants":
        for r in constants_report(a.dps):
            print(f"{r['name']:<8} = {r['formula']}")
            print(f"   calculator: {_fmt(r['value'], a.dps)}")
            print(f"   presses   : {r['presses']}  ({r['source']})")

    elif a.cmd == "test":
        ok, bad, text = run_tests()
        print(text)
        sys.exit(1 if bad else 0)



if __name__ == "__main__":
    main()
