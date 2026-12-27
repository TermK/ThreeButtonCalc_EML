"""
app.py -- Streamlit web calculator with three keys:  1 , EML , Ẑ

Run locally:   streamlit run app.py     (needs eml_calculator.py in the same folder)
Free hosting:  push the repo to GitHub, then deploy it on https://share.streamlit.io
               (main file: app.py, dependencies: requirements.txt).

All calculations are done by eml_calculator.py (unchanged).  This file only draws the
page: a display on top, three big keys under it, and a few tabs.

Display symbols: the engine prints plain words (eml, Z, gamma, pi, zeta(3), e^x).
`sym()` below swaps them for EML, Ẑ, γ, π, ζ(3), eˣ before anything is shown.
"""
import html
import re

import mpmath as mp
import streamlit as st

import eml_calculator as ec

st.set_page_config(page_title="1 · EML · Ẑ calculator", page_icon="🔢", layout="centered")
mp.mp.dps = 50


# =============================================================================
# LOOK: one colour theme (blue accent + dark display), phone-friendly
# =============================================================================
CSS = """
<style>
:root{--calc-w:380px;--accent:#2563eb;--accent-hi:#1d4ed8;--panel:#0f172a;--panel-fg:#e2e8f0;
      --panel-dim:#94a3b8;--err:#fca5a5;--line:rgba(128,128,128,.35)}

/* compact page */
.block-container{max-width:720px;padding:2.4rem .9rem 1.5rem !important}
[data-testid="stVerticalBlock"]{gap:.6rem !important}
[data-testid="stWidgetLabel"]{margin-bottom:0 !important}
h3{margin:0 !important;padding:0 !important}

/* display */
.lcd{background:var(--panel);color:var(--panel-fg);border-radius:12px;padding:.65rem .9rem;
     font-family:ui-monospace,Menlo,Consolas,"DejaVu Sans Mono",monospace}
.lcd-keys{color:var(--panel-dim);font-size:.85rem;min-height:1.2rem;word-break:break-word}
.lcd-val{font-size:clamp(1.05rem,4.9vw,1.65rem);font-weight:700;text-align:right;
         word-break:break-all;line-height:1.25;margin:.2rem 0}
.lcd-meta{color:var(--panel-dim);font-size:.78rem;text-align:right}
.lcd-stack{color:var(--panel-dim);font-size:.78rem;text-align:right;word-break:break-all;
           border-top:1px solid rgba(148,163,184,.25);margin-top:.35rem;padding-top:.25rem}
.lcd-err{color:var(--err);font-size:.85rem;margin-top:.3rem}

/* calculator block: display, keys and Undo/Clear share one compact width (--calc-w) */
.lcd{box-sizing:border-box;max-width:var(--calc-w);margin-left:auto;margin-right:auto}
div[data-testid="stHorizontalBlock"]:has(.stButton){max-width:var(--calc-w);
    margin-left:auto;margin-right:auto;width:100%}

/* keys: columns stay side by side on phones too */
div[data-testid="stHorizontalBlock"]{flex-wrap:nowrap !important;gap:.25rem !important;column-gap:.25rem !important}
div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"],
div[data-testid="stHorizontalBlock"] > div[data-testid="column"]{
    min-width:0 !important;flex:1 1 0 !important;width:auto !important}
.stButton button{width:100%;border-radius:10px;min-height:2.6rem;font-size:.95rem;font-weight:600;
    border:1px solid var(--line)}
.stButton button p{font-size:inherit !important;font-weight:inherit !important;
    margin:0 !important;line-height:1.1 !important}
.stButton button[kind="primary"],.stButton button[data-testid="stBaseButton-primary"]{
    background:var(--accent) !important;color:#fff !important;border:none !important;
    min-height:4.2rem;font-size:clamp(1.5rem,7vw,2rem);font-weight:700}
.stButton button[kind="primary"]:hover,.stButton button[data-testid="stBaseButton-primary"]:hover{
    background:var(--accent-hi) !important}

/* one table style for every tab */
.tbl{overflow-x:auto;border:1px solid var(--line);border-radius:10px}
.tbl table{border-collapse:collapse;width:100%;font-size:.82rem}
.tbl th{background:var(--panel);color:var(--panel-fg);text-align:left;padding:.4rem .6rem;
        white-space:nowrap;font-weight:600}
.tbl td{padding:.35rem .6rem;border-top:1px solid var(--line);vertical-align:top;
        font-family:ui-monospace,Menlo,Consolas,"DejaVu Sans Mono",monospace}
.tbl td:first-child{white-space:nowrap;font-weight:600}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# =============================================================================
# SYMBOLS: engine words -> display symbols (display only, never fed back in)
# =============================================================================
KEY_LABEL = {"1": "1", "eml": "EML", "Z": "Ẑ"}
CONST_LABEL = {"e": "e", "gamma": "γ", "pi": "π", "zeta(3)": "ζ(3)", "Catalan": "G",
               "catalan": "G", "ln2": "ln 2", "sqrt2": "√2", "phi": "φ"}
OP_LABEL = {"exp x": "eˣ", "ln x": "ln x", "x - y": "x − y", "x + y": "x + y",
            "x * y": "x × y", "x / y": "x ÷ y", "x ^ y": "xʸ", "-y": "−y"}

_SUBS = [
    (r"Z-hat", "Ẑ"),
    (r"(?m)^(\s*)Z(?=\s+=)", r"\1Ẑ"),            # tree lines:  "  Z   = ..."
    (r"'Z'", "'Ẑ'"),
    (r"\bZ(?=\()", "Ẑ"),                          # Z(1, 1)
    (r"\beml\b", "EML"),
    (r"\bgamma\b", "γ"),
    (r"\bpi\b", "π"),
    (r"\bzeta\(3\)", "ζ(3)"),
    (r"\bzeta\b", "ζ"),
    (r"\bpsi\b", "ψ"),
    (r"\bCatalan\b", "G"),
    (r"\bexp x\b", "eˣ"),
    (r"\bexp y\b", "eʸ"),
    (r"\bexp\(", "e^("),
    (r"e\^x\b", "eˣ"),
    (r"e\^y\b", "eʸ"),
    (r"e\^e\b", "eᵉ"),
]


def sym(text):
    """Replace plain engine words by EML, Ẑ, γ, π, ζ(3), eˣ ... for display."""
    text = str(text)
    for pat, rep in _SUBS:
        text = re.sub(pat, rep, text)
    return text


def keys_text(keys):
    """['1','1','eml'] -> '1 1 EML'"""
    return " ".join(KEY_LABEL.get(k, k) for k in keys)


def norm_input(text):
    """Typed text -> what the engine parses.  Accepts EML / eml, Ẑ / Z / z."""
    text = text.replace("Ẑ", "Z").replace("ẑ", "Z")
    text = re.sub(r"(?i)eml", "eml", text)
    return re.sub(r"\b[zZ]\b", "Z", text)


# =============================================================================
# SMALL HTML HELPERS: display + the one table style
# =============================================================================
def esc(x):
    return html.escape(str(x))


def lcd_html(keys_line, value, meta="", stack_lines=(), error=""):
    parts = [f'<div class="lcd"><div class="lcd-keys">{esc(keys_line)}</div>',
             f'<div class="lcd-val">{esc(value)}</div>']
    if meta:
        parts.append(f'<div class="lcd-meta">{esc(meta)}</div>')
    if stack_lines:
        parts.append('<div class="lcd-stack">' + "<br>".join(esc(s) for s in stack_lines) + "</div>")
    if error:
        parts.append(f'<div class="lcd-err">{esc(error)}</div>')
    parts.append("</div>")
    return "".join(parts)


def table(headers, rows):
    """The single table style used on every tab (scrolls sideways on a phone)."""
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in r) + "</tr>" for r in rows)
    st.markdown(f'<div class="tbl"><table><thead><tr>{head}</tr></thead>'
                f"<tbody>{body}</tbody></table></div>", unsafe_allow_html=True)


def num(v, digits):
    return mp.nstr(ec.real_part(v), digits)


# =============================================================================
# PAGE
# =============================================================================
st.markdown("### 1 · EML · Ẑ calculator")
st.markdown(
    "Three keys: **1**, **EML** = eˣ − ln y, **Ẑ** = ζ(s, a) − 1/(s − 1). "
    "Press them in order (RPN): `1 1 EML` → e, `1 1 Ẑ` → γ."
)

tab_calc, tab_ops, tab_const, tab_check = st.tabs(["Calculator", "Operations", "Constants", "Checks"])


# ----------------------------------------------------------------------------- calculator
with tab_calc:
    if "pressed" not in st.session_state:
        st.session_state.pressed = []
        st.session_state.msg = ""

    def press(k):
        try:
            ec.parse_rpn(" ".join(st.session_state.pressed + [k]))   # validate
            st.session_state.pressed.append(k)
            st.session_state.msg = ""
        except ValueError as e:
            st.session_state.msg = str(e)

    def undo():
        if st.session_state.pressed:
            st.session_state.pressed.pop()
        st.session_state.msg = ""

    def clear():
        st.session_state.pressed.clear()
        st.session_state.msg = ""

    display = st.container()                       # filled further down, shown on top

    k1, k2, k3 = st.columns(3)
    k1.button("1", key="key_1", on_click=press, args=("1",), type="primary")
    k2.button("EML", key="key_eml", on_click=press, args=("eml",), type="primary")
    k3.button("Ẑ", key="key_z", on_click=press, args=("Z",), type="primary")

    u1, u2 = st.columns(2)
    u1.button("⌫ Undo", key="undo", on_click=undo)
    u2.button("Clear", key="clear", on_click=clear)

    typed = st.text_input("Type instead", label_visibility="collapsed",
                          placeholder="or type:  EML(1, EML(1, 1))   or   1 1 EML   or   Ẑ(1, 1)")
    digits = st.slider("Digits", 5, 50, 30)

    # ---- evaluate (same logic as before) ----
    stack, err = [], st.session_state.msg
    try:
        if typed.strip():
            t = norm_input(typed)
            stack = [ec.parse_expr(t)] if "(" in t else ec.parse_rpn(t)
            shown = "typed: " + sym(typed.strip())
        else:
            stack = ec.parse_rpn(" ".join(st.session_state.pressed))
            shown = keys_text(st.session_state.pressed)
    except ValueError as e:
        err, shown = str(e), ""
    if not shown and not err:
        shown = "Press 1 to begin"

    value, meta, stack_lines, top = "—", "", [], None
    if stack:
        top = stack[-1]
        try:
            value = num(top.value, digits)
            who = None
            v = ec.real_part(top.value)
            if isinstance(v, mp.mpf):
                for name, (_n, ref, _f) in ec.build_constants().items():
                    if abs(v - ref()) < mp.mpf(10) ** -30:
                        who = CONST_LABEL.get(name, name)
            meta = f"{top.size} presses" + (f"  ·  = {who}" if who else "")
            stack_lines = [f"#{i + 2}  {num(n.value, digits)}  [{n.size}]"
                           for i, n in enumerate(reversed(stack[:-1]))]
        except Exception as exc:                   # e.g. log of zero somewhere in the tree
            value, err = "Error", err or f"Can't evaluate this: {exc}"
    with display:
        st.markdown(lcd_html(shown, value, meta, stack_lines, sym(err)), unsafe_allow_html=True)

    # ---- how was this built ----
    if top is not None and value != "Error":
        with st.expander("How was this built?", expanded=True):
            st.markdown("**Keys (RPN):** `" + " ".join(KEY_LABEL.get(k, k) for k in ec.rpn_keys(top, 80)) + "`")
            st.markdown("**Expression**")
            st.code(sym(ec.expr_str(top, 400)), language=None)
            st.markdown("**Tree** (one line = one press)")
            st.code(sym("\n".join(ec.tree_lines(top, max_depth=6))), language=None)
            if top.op == "eml":
                x, y = top.kids
                st.markdown(f"Last press: EML(x, y) = eˣ − ln y with x = {num(x.value, 15)}, "
                            f"y = {num(y.value, 15)}.")
            elif top.op == "Z":
                s, a = top.kids
                if s.value == 1:
                    st.markdown("s = 1 is the pole of ζ, so Ẑ(1, a) = **−ψ(a)** (digamma).")
                else:
                    st.markdown("Ẑ(s, a) = ζ(s, a) − 1/(s − 1).")


# ----------------------------------------------------------------------------- operations
with tab_ops:
    st.markdown("Everything here is rebuilt from **1** and **EML** alone.")
    table(["Operation", "Built as", "Note"],
          [(OP_LABEL.get(a, a), sym(b), sym(c)) for a, b, c in ec.primitive_formulas()])
    st.caption("0 and −y use ln 0 = −∞ (arXiv 2603.21852). sin and cos are built for 0 < x < π.")
    if st.button("Run all and compare with mpmath", key="run_prims"):
        rows = ec.primitive_report()
        table(["Operation", "Input", "Calculator", "mpmath", "Digits", "Presses"],
              [(OP_LABEL.get(r["op"], r["op"]), r["args"], num(r["value"], 25),
                num(r["reference"], 25), r["digits"], r["presses"]) for r in rows])


# ----------------------------------------------------------------------------- constants
with tab_const:
    st.markdown("Find the shortest key sequence for a constant (breadth-first, so the first hit is shortest).")
    c1, c2 = st.columns(2)
    target = c1.selectbox("Target", list(ec.TARGETS), format_func=lambda t: CONST_LABEL.get(t, t))
    max_size = c2.select_slider("Max presses", options=[3, 5, 7, 9, 11, 13], value=9)
    rel = st.checkbox("Also allow relations such as π = r₀ + r₁·v + r₂·ln 2 (PSLQ)", value=True)

    @st.cache_data(show_spinner=False)
    def _find(t, m, r):
        res = ec.find_constant(t, m, relations=r)
        if not res:
            return None
        n = res["node"]
        return dict(kind=res["kind"], size=res["size"], expr=ec.expr_str(n, 300),
                    keys=[KEY_LABEL.get(k, k) for k in ec.rpn_keys(n, 100)],
                    value=mp.nstr(n.value, 25), relation=res["relation"])

    if st.button("Search", key="search"):
        with st.spinner("searching…"):
            out = _find(target, max_size, rel)
        if out is None:
            st.warning(f"Nothing within {max_size} presses. Raw keys only reach numbers built from 1, "
                       "so π, ζ(3) or G need arithmetic first (see the table below).")
        else:
            st.success(f"{out['kind']} match with {out['size']} presses")
            st.code(sym(out["expr"]), language=None)
            st.markdown("Keys: `" + " ".join(out["keys"]) + "`")
            st.markdown(f"Value: `{out['value']}`")
            if out["relation"]:
                st.markdown(f"Target = `{sym(out['relation'])}`")

    st.markdown("**Known formulas** (arithmetic included, true press counts)")
    table(["Constant", "Built as", "Presses"],
          [(CONST_LABEL.get(r["name"], r["name"]), sym(r["formula"]), r["presses"])
           for r in ec.constants_report(50)])


# ----------------------------------------------------------------------------- checks
with tab_check:
    st.markdown("Calculator against mpmath's built-in values.")
    dps = st.slider("Precision (digits)", 20, 100, 50)
    table(["Constant", "Calculator", "mpmath", "Digits", "Presses"],
          [(CONST_LABEL.get(r["name"], r["name"]), num(r["value"], min(dps, 30)),
            num(r["reference"], min(dps, 30)), r["digits"], r["presses"])
           for r in ec.constants_report(dps)])
    if st.button("Run all checks", key="run_tests"):
        ok, bad, text = ec.run_tests()
        (st.success if not bad else st.error)(f"{ok} passed, {bad} failed")
        st.code(sym(text), language=None)
