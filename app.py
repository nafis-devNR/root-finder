import streamlit as st
import sympy as sp
import numpy as np
import matplotlib.pyplot as plt

from methods import bisection, false_position


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Root Finder | Numerical Methods",
    page_icon="📐",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>
    /* ---------- Global ---------- */
    .stApp {
        background:
            radial-gradient(circle at 15% 10%, rgba(56,189,248,.08), transparent 28%),
            radial-gradient(circle at 85% 5%, rgba(99,102,241,.07), transparent 25%),
            #07111f;
        color: #e5eef8;
    }

    .block-container {
        max-width: 1380px;
        padding-top: 2.4rem;
        padding-bottom: 3rem;
    }

    /* ---------- Hide Streamlit chrome ---------- */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* ---------- Hero ---------- */
    .hero {
        padding: 34px 36px 30px 36px;
        border: 1px solid rgba(148,163,184,.18);
        border-radius: 24px;
        background: linear-gradient(135deg, rgba(15,23,42,.96), rgba(12,31,52,.92));
        box-shadow: 0 18px 55px rgba(0,0,0,.25);
        margin-bottom: 28px;
    }

    .hero-badge {
        display: inline-block;
        padding: 6px 12px;
        border-radius: 999px;
        background: rgba(56,189,248,.12);
        border: 1px solid rgba(56,189,248,.25);
        color: #7dd3fc;
        font-size: 13px;
        font-weight: 700;
        letter-spacing: .5px;
        margin-bottom: 14px;
    }

    .hero-title {
        font-size: 48px;
        line-height: 1.05;
        font-weight: 850;
        letter-spacing: -1.5px;
        color: #f8fafc;
        margin: 0;
    }

    .hero-subtitle {
        margin-top: 12px;
        font-size: 19px;
        color: #94a3b8;
        line-height: 1.6;
        max-width: 850px;
    }

    /* ---------- Section title ---------- */
    .section-title {
        font-size: 27px;
        font-weight: 800;
        color: #f8fafc;
        margin: 26px 0 13px 0;
        letter-spacing: -.4px;
    }

    .section-caption {
        color: #94a3b8;
        font-size: 14px;
        margin-bottom: 15px;
    }

    /* ---------- Cards ---------- */
    .card {
        background: rgba(15,23,42,.86);
        border: 1px solid rgba(148,163,184,.16);
        border-radius: 18px;
        padding: 22px;
        margin-bottom: 18px;
        box-shadow: 0 10px 35px rgba(0,0,0,.12);
    }

    .card-title {
        color: #f8fafc;
        font-size: 18px;
        font-weight: 750;
        margin-bottom: 7px;
    }

    .card-text {
        color: #94a3b8;
        line-height: 1.65;
        font-size: 14px;
    }

    /* ---------- Inputs ---------- */
    label {
        color: #dbeafe !important;
        font-weight: 650 !important;
    }

    div[data-baseweb="input"],
    div[data-baseweb="select"] {
        background: #0b1729 !important;
        border: 1px solid #263a53 !important;
        border-radius: 11px !important;
        min-height: 48px;
    }

    div[data-baseweb="input"]:focus-within,
    div[data-baseweb="select"]:focus-within {
        border-color: #38bdf8 !important;
        box-shadow: 0 0 0 1px #38bdf8 !important;
    }

    div[data-baseweb="input"] input {
        color: #f8fafc !important;
        font-size: 16px !important;
    }

    /* ---------- Buttons ---------- */
    .stButton > button {
        min-height: 50px;
        border-radius: 11px;
        border: 1px solid rgba(56,189,248,.45);
        background: linear-gradient(135deg, #0ea5e9, #2563eb);
        color: white;
        font-size: 16px;
        font-weight: 750;
        transition: all .18s ease;
        box-shadow: 0 8px 22px rgba(37,99,235,.18);
    }

    .stButton > button:hover {
        transform: translateY(-1px);
        border-color: #7dd3fc;
        box-shadow: 0 11px 28px rgba(37,99,235,.28);
    }

    /* ---------- Metrics ---------- */
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, #0f1d31, #0b1729);
        border: 1px solid rgba(56,189,248,.18);
        border-radius: 16px;
        padding: 18px;
        min-height: 112px;
    }

    [data-testid="stMetricLabel"] {
        color: #94a3b8 !important;
        font-weight: 650 !important;
    }

    [data-testid="stMetricValue"] {
        color: #7dd3fc !important;
        font-weight: 800 !important;
    }

    /* ---------- Dataframe / expanders ---------- */
    [data-testid="stDataFrame"] {
        border: 1px solid rgba(148,163,184,.15);
        border-radius: 13px;
        overflow: hidden;
    }

    div[data-testid="stExpander"] {
        background: rgba(15,23,42,.8);
        border: 1px solid rgba(148,163,184,.16);
        border-radius: 14px;
    }

    /* ---------- Alerts ---------- */
    div[data-testid="stAlert"] {
        border-radius: 12px;
    }

    /* ---------- Footer ---------- */
    .footer {
        text-align: center;
        color: #64748b;
        font-size: 13px;
        padding: 25px 0 5px 0;
    }

    .pill {
        display: inline-block;
        padding: 5px 10px;
        margin-right: 6px;
        border-radius: 999px;
        background: rgba(148,163,184,.08);
        border: 1px solid rgba(148,163,184,.15);
        color: #cbd5e1;
        font-size: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# HERO
# ============================================================

st.markdown(
    """
    <div class="hero">
        <div class="hero-badge">NUMERICAL METHODS • ROOT FINDING</div>
        <div class="hero-title">📐 Root Finder</div>
        <div class="hero-subtitle">
            An interactive simulator for solving nonlinear equations
            using the <b>Bisection</b> and <b>False Position</b> methods.
        </div>
        <div style="margin-top:18px;">
            <span class="pill">Bisection</span>
            <span class="pill">False Position</span>
            <span class="pill">Iteration Analysis</span>
            <span class="pill">Function Graph</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# QUICK EXAMPLES
# ============================================================

st.markdown('<div class="section-title">⚡ Quick Examples</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-caption">Choose a ready-made equation or enter your own function below.</div>',
    unsafe_allow_html=True,
)

example_functions = {
    "Custom Function": {"function": "x^3 - x - 2", "a": 1.0, "b": 2.0},
    "x³ − x − 2": {"function": "x^3 - x - 2", "a": 1.0, "b": 2.0},
    "x² − 4": {"function": "x^2 - 4", "a": 1.0, "b": 3.0},
    "x² + 2x − 3": {"function": "x^2 + 2*x - 3", "a": 0.0, "b": 2.0},
    "cos(x) − x": {"function": "cos(x) - x", "a": 0.0, "b": 1.0},
}

example = st.selectbox(
    "Choose an example",
    list(example_functions.keys()),
    label_visibility="collapsed",
)

selected_example = example_functions[example]
default_function = selected_example["function"]
default_a = selected_example["a"]
default_b = selected_example["b"]


# ============================================================
# INPUT CARD
# ============================================================

st.markdown('<div class="section-title">🔢 Problem Setup</div>', unsafe_allow_html=True)

st.markdown('<div class="card">', unsafe_allow_html=True)

function_input = st.text_input(
    "Function f(x)",
    value=default_function,
    placeholder="Example: x^3 - x - 2",
)

function_input = function_input.replace("^", "**")

st.markdown(
    '<div class="card-text">Use <b>^</b> or <b>**</b> for powers. Example: x^3 - x - 2</div>',
    unsafe_allow_html=True,
)

st.write("")

col1, col2 = st.columns(2)

with col1:
    a = st.number_input(
        "Lower Bound (a)",
        value=default_a,
        format="%.4f",
    )

with col2:
    b = st.number_input(
        "Upper Bound (b)",
        value=default_b,
        format="%.4f",
    )

col3, col4 = st.columns(2)

with col3:
    tolerance = st.number_input(
        "Tolerance",
        min_value=0.00000001,
        value=0.00001,
        format="%.8f",
    )

with col4:
    max_iterations = st.number_input(
        "Maximum Iterations",
        min_value=1,
        value=100,
        step=1,
    )

method = st.selectbox(
    "Select Method",
    ["Bisection", "False Position"],
)

st.write("")

calculate_clicked = st.button(
    "🚀 Calculate Root",
    use_container_width=True,
)

st.markdown("</div>", unsafe_allow_html=True)


# ============================================================
# CALCULATION
# ============================================================

if calculate_clicked:
    try:
        if tolerance <= 0:
            st.error("❌ Tolerance must be greater than 0.")
            st.stop()

        if max_iterations <= 0:
            st.error("❌ Maximum iterations must be greater than 0.")
            st.stop()

        if a >= b:
            st.error("❌ Lower Bound (a) must be smaller than Upper Bound (b).")
            st.stop()

        x = sp.symbols("x")
        expression = sp.sympify(function_input)
        f = sp.lambdify(x, expression, "math")

        fa = f(a)
        fb = f(b)

        if fa * fb > 0:
            st.error(
                "❌ No sign change detected in the selected interval. "
                "Please choose a different interval."
            )
            st.stop()

        if fa == 0:
            st.success(f"✅ Exact root found at a = {a:.8f}")
            st.stop()

        if fb == 0:
            st.success(f"✅ Exact root found at b = {b:.8f}")
            st.stop()

        if method == "Bisection":
            root, data = bisection(
                f=f,
                a=a,
                b=b,
                tolerance=tolerance,
                max_iterations=int(max_iterations),
            )
        else:
            root, data = false_position(
                f=f,
                a=a,
                b=b,
                tolerance=tolerance,
                max_iterations=int(max_iterations),
            )

        final_error = data[-1]["Error"]
        if final_error is None:
            final_error = 0.0

        # ========================================================
        # RESULT
        # ========================================================

        st.markdown('<div class="section-title">📊 Results</div>', unsafe_allow_html=True)
        st.success("✅ Calculation completed successfully!")

        result_col1, result_col2, result_col3, result_col4 = st.columns(4)

        with result_col1:
            st.metric("Method", method)

        with result_col2:
            st.metric("Approx. Root", f"{root:.8f}")

        with result_col3:
            st.metric("Iterations", len(data))

        with result_col4:
            st.metric("Final Error", f"{final_error:.8f}")

        # ========================================================
        # GRAPH
        # ========================================================

        st.markdown('<div class="section-title">📈 Function Graph</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-caption">Visual representation of the function and calculated root.</div>',
            unsafe_allow_html=True,
        )

        padding = max((b - a) * 0.20, 1)

        x_values = np.linspace(a - padding, b + padding, 600)
        y_values = [f(value) for value in x_values]

        fig, ax = plt.subplots(figsize=(12, 5.5))
        ax.plot(
            x_values,
            y_values,
            linewidth=2.5,
            label="f(x)",
        )
        ax.axhline(y=0, linewidth=1)

        ax.scatter(
            [root],
            [f(root)],
            s=140,
            label=f"Root ≈ {root:.8f}",
            zorder=5,
        )

        ax.set_xlabel("x", fontsize=12)
        ax.set_ylabel("f(x)", fontsize=12)
        ax.set_title(f"f(x) = {function_input}", fontsize=15)
        ax.grid(True, alpha=0.25)
        ax.legend()

        st.pyplot(fig, use_container_width=True)

        # ========================================================
        # ITERATION DETAILS
        # ========================================================

        st.markdown('<div class="section-title">📋 Iteration Details</div>', unsafe_allow_html=True)

        formatted_data = []

        for row in data:
            formatted_data.append(
                {
                    "Iteration": row["Iteration"],
                    "a": f"{row['a']:.8f}",
                    "b": f"{row['b']:.8f}",
                    "c": f"{row['c']:.8f}",
                    "f(c)": f"{row['f(c)']:.8f}",
                    "Error": (
                        "—"
                        if row["Error"] is None
                        else f"{row['Error']:.8f}"
                    ),
                }
            )

        with st.expander("🔍 Show detailed iteration calculations"):
            st.dataframe(
                formatted_data,
                use_container_width=True,
                hide_index=True,
            )

    except Exception as e:
        st.error(f"❌ Invalid input or calculation error: {e}")


# ============================================================
# METHOD COMPARISON
# ============================================================

st.divider()
st.markdown('<div class="section-title">⚖️ Method Comparison</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-caption">Compare both algorithms using the same function, interval, tolerance and iteration limit.</div>',
    unsafe_allow_html=True,
)

compare_clicked = st.button(
    "🔍 Compare Both Methods",
    use_container_width=True,
)

if compare_clicked:
    try:
        if tolerance <= 0:
            st.error("❌ Tolerance must be greater than 0.")
            st.stop()

        if max_iterations <= 0:
            st.error("❌ Maximum iterations must be greater than 0.")
            st.stop()

        if a >= b:
            st.error("❌ Lower Bound (a) must be smaller than Upper Bound (b).")
            st.stop()

        x = sp.symbols("x")
        expression = sp.sympify(function_input)
        f = sp.lambdify(x, expression, "math")

        fa = f(a)
        fb = f(b)

        if fa * fb > 0:
            st.error(
                "❌ No sign change detected in the selected interval. "
                "Please choose a different interval."
            )
            st.stop()

        if fa == 0:
            st.success(f"✅ Exact root found at a = {a:.8f}")
            st.stop()

        if fb == 0:
            st.success(f"✅ Exact root found at b = {b:.8f}")
            st.stop()

        bisection_root, bisection_data = bisection(
            f=f,
            a=a,
            b=b,
            tolerance=tolerance,
            max_iterations=int(max_iterations),
        )

        false_root, false_data = false_position(
            f=f,
            a=a,
            b=b,
            tolerance=tolerance,
            max_iterations=int(max_iterations),
        )

        bisection_error = bisection_data[-1]["Error"]
        false_error = false_data[-1]["Error"]

        if bisection_error is None:
            bisection_error = 0.0

        if false_error is None:
            false_error = 0.0

        comparison_data = [
            {
                "Method": "Bisection",
                "Approximate Root": f"{bisection_root:.8f}",
                "Iterations": len(bisection_data),
                "Final Error": f"{bisection_error:.8f}",
            },
            {
                "Method": "False Position",
                "Approximate Root": f"{false_root:.8f}",
                "Iterations": len(false_data),
                "Final Error": f"{false_error:.8f}",
            },
        ]

        st.dataframe(
            comparison_data,
            use_container_width=True,
            hide_index=True,
        )

        if len(bisection_data) < len(false_data):
            st.info("⚡ Bisection required fewer iterations for this input.")
        elif len(false_data) < len(bisection_data):
            st.info("⚡ False Position required fewer iterations for this input.")
        else:
            st.info("⚡ Both methods required the same number of iterations for this input.")

    except Exception as e:
        st.error(f"❌ Comparison error: {e}")


# ============================================================
# HOW TO USE
# ============================================================

st.divider()
st.markdown('<div class="section-title">❓ How to Use</div>', unsafe_allow_html=True)

with st.expander("📖 Open Instructions"):
    st.markdown(
        """
        **1. Enter the function**  
        Example: `x^3 - x - 2`

        **2. Set the interval**  
        Enter the lower bound `a` and upper bound `b`.

        **3. Set tolerance**  
        Smaller tolerance usually produces a more accurate result.

        **4. Set maximum iterations**  
        This controls the maximum number of iterations.

        **5. Select a method**  
        Choose either **Bisection** or **False Position**.

        **6. Calculate**  
        View the approximate root, iterations, final error,
        detailed iteration results and function graph.

        **7. Compare**  
        Use **Compare Both Methods** to compare both algorithms.
        """
    )


# ============================================================
# ABOUT METHODS
# ============================================================

st.markdown('<div class="section-title">📚 About the Methods</div>', unsafe_allow_html=True)

info1, info2 = st.columns(2)

with info1:
    st.markdown(
        """
        <div class="card">
            <div class="card-title">🔹 Bisection Method</div>
            <div class="card-text">
                Bisection repeatedly divides the interval into two halves
                and keeps the half that contains the root.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with info2:
    st.markdown(
        """
        <div class="card">
            <div class="card-title">🔹 False Position Method</div>
            <div class="card-text">
                False Position uses straight-line interpolation between
                the endpoints to estimate the root.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div class="footer">
        Numerical Methods Project • Bisection & False Position
    </div>
    """,
    unsafe_allow_html=True,
)