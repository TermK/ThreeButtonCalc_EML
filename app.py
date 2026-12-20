"""
app.py -- Streamlit front end for the three-key EML calculator.

Run locally:   streamlit run app.py   (needs eml_calculator.py in the same folder)
Free hosting:  push the repo to GitHub, then deploy it on https://share.streamlit.io
               (main file: app.py, dependencies: requirements.txt).
"""
import mpmath as mp
import streamlit as st

import eml_calculator as ec

st.set_page_config(page_title="Three-key EML calculator", page_icon="🔢", layout="wide")
mp.mp.dps = 50

# make st.button full-width inside its column (works on every Streamlit version)
st.markdown("<style>div.stButton > button {width: 100%;}</style>", unsafe_allow_html=True)

st.title("🔢 The three-key calculator")
st.markdown(
    "Keys: **1**, **eml(x, y) = eˣ − ln y**, and **Ẑ(s, a) = ζ(s, a) − 1/(s − 1)**. "
    "Keys work in *postfix* order like an RPN calculator: press **1** to push a one; "
    "**eml** / **Ẑ** take the last two numbers on the stack and replace them with the result."
)

tab_calc, tab_prim, tab_find, tab_check = st.tabs(
    ["Calculator", "Primitives from eml", "Constant finder", "Checks vs mpmath"])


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

    c1, c2, c3, c4, c5 = st.columns([2, 2, 2, 1, 1])
    c1.button("1", on_click=press, args=("1",), type="primary")
    c2.button("eml", on_click=press, args=("eml",), type="primary")
    c3.button("Ẑ", on_click=press, args=("Z",), type="primary")
    c4.button("⌫ undo", on_click=lambda: st.session_state.pressed.pop() if st.session_state.pressed else None)
    c5.button("clear", on_click=lambda: st.session_state.pressed.clear())

    if st.session_state.msg:
        st.warning(st.session_state.msg)

    typed = st.text_input("…or type an expression / key sequence",
                          placeholder="eml(1, eml(1, 1))   or   1 1 eml   or   Z(1, 1)")
    digits = st.slider("Digits to show", 5, 50, 30)

    stack, err = [], None
    try:
        if typed.strip():
            stack = [ec.parse_expr(typed)] if "(" in typed else ec.parse_rpn(typed)
            shown_keys = ["(typed)"]
        else:
            stack = ec.parse_rpn(" ".join(st.session_state.pressed))
            shown_keys = st.session_state.pressed
    except ValueError as e:
        err = str(e)
        shown_keys = []

    st.markdown("**Keys pressed:** " + (" ".join(f"`{k}`" for k in shown_keys) or "_none yet_"))

    if err:
        st.error(err)
    elif not stack:
        st.info("Press **1** to begin.")
    else:
        for i, node in enumerate(reversed(stack)):
            label = "Result" if (len(stack) == 1) else f"Stack level {i + 1}"
            st.markdown(f"### {label}")
            st.code(ec.expr_str(node, 400), language=None)
            val = ec.real_part(node.value)
            st.metric("Value", mp.nstr(val, digits))
            st.caption(f"{node.size} key presses")
        if len(stack) == 1:
            node = stack[0]
            with st.expander("🔍 How was this built?", expanded=True):
                st.markdown("**Key sequence (RPN):** " + " ".join(f"`{k}`" for k in ec.rpn_keys(node, 80)))
                st.markdown("**Evaluation tree** (each line = one key press):")
                st.code("\n".join(ec.tree_lines(node, max_depth=6)), language=None)
                # identify the value if it matches a known constant
                v = ec.real_part(node.value)
                for name, (n2, ref, formula) in ec.build_constants().items():
                    if isinstance(v, mp.mpf) and abs(v - ref()) < mp.mpf(10) ** -30:
                        st.success(f"This value is **{name}** (to 30+ digits).")
                if node.op == "eml":
                    x, y = node.kids
                    st.markdown(f"Last press: eml(x, y) = e^x − ln y with  "
                                f"x = {mp.nstr(ec.real_part(x.value), 15)},  "
                                f"y = {mp.nstr(ec.real_part(y.value), 15)}.")
                if node.op == "Z":
                    s, a = node.kids
                    if s.value == 1:
                        st.markdown("s = 1 is a pole of ζ; Ẑ is its regular part, "
                                    "so the value is **−ψ(a)** (digamma).")
                    else:
                        st.markdown("Ẑ(s, a) = ζ(s, a) − 1/(s − 1).")

    st.markdown("---")
    st.markdown("**Try:** `1 1 eml` → e · `1 1 Z` → γ · `1 1 eml 1 eml` → eᵉ")


# ----------------------------------------------------------------------------- primitives
with tab_prim:
    st.subheader("Rebuilding ordinary arithmetic from eml alone")
    st.table([{"primitive": a, "recipe": b, "why": c} for a, b, c in ec.primitive_formulas()])
    st.caption("0 and negation use ln 0 = −∞ (extended reals), as in arXiv 2603.21852. "
               "sin/cos are built for 0 < x < π.")
    if st.button("Run all primitives and compare with mpmath"):
        rows = ec.primitive_report()
        st.dataframe([{
            "op": r["op"], "args": r["args"],
            "calculator": mp.nstr(ec.real_part(r["value"]), 25),
            "mpmath": mp.nstr(r["reference"], 25),
            "matching digits": r["digits"], "key presses": r["presses"]} for r in rows])


# ----------------------------------------------------------------------------- finder
with tab_find:
    st.subheader("Shortest key sequence for a constant")
    st.markdown("Searches every key sequence up to N presses (breadth first, so the "
                "first hit is shortest). With *relations* on, it also accepts "
                "`target = r₀ + r₁·v + r₂·ln 2` (PSLQ), which is how π appears.")
    target = st.selectbox("Target", list(ec.TARGETS))
    max_size = st.select_slider("Max key presses", options=[3, 5, 7, 9, 11, 13], value=9)
    rel = st.checkbox("Allow relations (PSLQ)", value=True)

    @st.cache_data(show_spinner=False)
    def _find(t, m, r):
        res = ec.find_constant(t, m, relations=r)
        if not res:
            return None
        n = res["node"]
        return dict(kind=res["kind"], size=res["size"], expr=ec.expr_str(n, 300),
                    keys=" ".join(ec.rpn_keys(n, 100)), value=mp.nstr(n.value, 25),
                    relation=res["relation"])

    if st.button("Search"):
        with st.spinner("searching…"):
            out = _find(target, max_size, rel)
        if out is None:
            st.warning(f"Nothing within {max_size} presses. Raw keys only reach numbers built "
                       "from 1, so constants like π or ζ(3) need arithmetic first "
                       "(see the next block).")
        else:
            st.success(f"{out['kind']} match with {out['size']} key presses")
            st.code(out["expr"], language=None)
            st.markdown("Keys: " + out["keys"])
            st.markdown(f"Value of expression: `{out['value']}`")
            if out["relation"]:
                st.markdown(f"Target = `{out['relation']}`")

    st.markdown("#### Known formulas (arithmetic built from eml, true press counts)")
    st.dataframe([{"constant": r["name"], "formula": r["formula"], "key presses": r["presses"]}
                  for r in ec.constants_report(50)])


# ----------------------------------------------------------------------------- checks
with tab_check:
    st.subheader("Calculator vs mpmath built-ins")
    dps = st.slider("Precision (digits)", 20, 100, 50)
    rows = ec.constants_report(dps)
    st.dataframe([{
        "constant": r["name"], "formula": r["formula"],
        "calculator": mp.nstr(ec.real_part(r["value"]), min(dps, 40)),
        "mpmath": mp.nstr(r["reference"], min(dps, 40)),
        "matching digits": r["digits"], "key presses": r["presses"]} for r in rows])
    if st.button("Run full test suite"):
        ok, bad, text = ec.run_tests()
        (st.success if not bad else st.error)(f"{ok} passed, {bad} failed")
        st.code(text, language=None)
