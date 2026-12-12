
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

st.set_page_config(
    page_title="NUSA | Economic Intelligence",
    page_icon="◈",
    layout="wide"
)

# ===== CUSTOM DESIGN =====
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&family=DM+Sans:wght@400;500;600;700&display=swap');

.stApp {
    background: #080d18;
    color: #edf4ff;
    font-family: 'DM Sans', sans-serif;
}
.block-container {
    max-width: 1450px;
    padding: 2.5rem 3rem;
}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stSidebar"] {
    background: #0d1727;
    border-right: 1px solid #253750;
}
[data-testid="stSidebar"] * {color: #dce8f7;}
h1,h2,h3 {font-family: 'Manrope',sans-serif !important;color:#f4f7ff !important;}

.hero {
    padding: 48px;
    border-radius: 25px;
    background: linear-gradient(120deg,#12344c,#292044);
    border: 1px solid #385775;
    position: relative;
    overflow: hidden;
    animation: fadein .8s ease;
}
.hero:after {
    content:"";
    position:absolute;
    width:300px;height:300px;
    right:-100px;top:-160px;
    border-radius:50%;
    background:#55d9ff30;
    filter:blur(20px);
}
.eyebrow {
    color:#64ddff;
    font-size:11px;
    font-weight:800;
    letter-spacing:3px;
}
.hero h1 {
    font-size:48px;
    line-height:1.12;
    font-weight:800;
    margin:16px 0;
}
.hero p {
    color:#c2d2e5;
    font-size:15px;
    max-width:650px;
    line-height:1.8;
}
.pill {
    display:inline-block;
    padding:9px 15px;
    border:1px solid #55d9ff66;
    border-radius:30px;
    color:#9ceaff;
    background:#55d9ff12;
    font-size:11px;
    letter-spacing:1px;
    margin-top:15px;
}
.section-label {
    color:#5bd9ff;
    font-size:11px;
    font-weight:800;
    letter-spacing:2px;
    margin-top:32px;
}
.section-title {
    font-family:'Manrope',sans-serif;
    font-size:25px;
    font-weight:800;
    margin:5px 0 18px;
}
.metric {
    background:linear-gradient(145deg,#172941,#101a2a);
    border:1px solid #2b415d;
    border-radius:18px;
    padding:23px;
    min-height:135px;
    transition:all .25s ease;
    animation:fadein .8s ease;
}
.metric:hover {
    transform:translateY(-6px);
    border-color:#5bd9ff;
    box-shadow:0 12px 30px #31b9e522;
}
.metric-label {
    color:#91a8c2;
    font-size:11px;
    font-weight:700;
    letter-spacing:1px;
}
.metric-value {
    font-family:'Manrope',sans-serif;
    font-size:30px;
    font-weight:800;
    margin-top:12px;
    color:white;
}
.metric-note {
    color:#62dcb9;
    font-size:11px;
    margin-top:5px;
}
.panel {
    background:#101b2c;
    border:1px solid #2b405b;
    border-radius:18px;
    padding:20px;
}
.stButton button,.stDownloadButton button {
    background:linear-gradient(100deg,#147fa5,#6851b9);
    border:1px solid #55d9ff55;
    color:white;
    border-radius:10px;
    font-weight:700;
}
.stButton button:hover,.stDownloadButton button:hover {
    transform:translateY(-2px);
    border-color:#55d9ff;
    color:white;
}
div[data-testid="stTabs"] button {
    color:#a9bad0 !important;
    font-weight:700;
}
div[data-testid="stTabs"] button[aria-selected="true"] {
    color:#5bd9ff !important;
    border-bottom:2px solid #5bd9ff !important;
}
@keyframes fadein {
    from {opacity:0;transform:translateY(15px);}
    to {opacity:1;transform:translateY(0);}
}
</style>
""", unsafe_allow_html=True)


# ===== LOAD DATA =====
@st.cache_data
def load_data():
    data = pd.read_csv("dataset.csv")
    data["Year"] = pd.to_numeric(data["Year"], errors="coerce")
    data["GDP_growth_annual_percent"] = pd.to_numeric(
        data["GDP_growth_annual_percent"], errors="coerce"
    )
    return data.dropna(
        subset=["Year", "GDP_growth_annual_percent"]
    ).sort_values("Year").reset_index(drop=True)

try:
    df = load_data()
except Exception as e:
    st.error(f"Dataset tidak dapat dibaca: {e}")
    st.stop()

years = df["Year"].to_numpy(dtype=float)
actual = df["GDP_growth_annual_percent"].to_numpy(dtype=float)
y0 = float(actual[0])
duration = float(years[-1] - years[0])


# ===== EULER METHOD =====
def metode_euler(y0, a, b, h, duration):
    times = [0.0]
    values = [y0]
    t = 0.0
    y = y0

    while t < duration - 1e-10:
        dt = min(h, duration - t)
        y = y + dt * (a - b * y)
        t += dt
        times.append(t)
        values.append(y)

    return np.array(times), np.array(values)


# ===== SIDEBAR =====
with st.sidebar:
    st.markdown("## ◈ NUSA")
    st.caption("ECONOMIC INTELLIGENCE")
    st.divider()

    st.markdown("### SIMULATION CONTROL")
    a = st.slider("Parameter a", -2.0, 2.0, 0.04, 0.01)
    b = st.slider("Parameter b", 0.0, 1.0, 0.01, 0.01)
    h = st.slider("Step size (h)", 0.1, 2.0, 1.0, 0.1)

    st.divider()
    st.markdown("### MATHEMATICAL MODEL")
    st.latex(r"\frac{dG}{dt}=a-bG")
    st.caption(f"PERIOD: {int(years[0])}–{int(years[-1])}")
    st.caption(f"DATA POINTS: {len(df)}")


# ===== CALCULATE =====
t_sim, y_sim = metode_euler(y0, a, b, h, duration)
simulation = np.interp(years - years[0], t_sim, y_sim)

mse = float(np.mean((actual - simulation) ** 2))
rmse = float(np.sqrt(mse))
mae = float(np.mean(np.abs(actual - simulation)))


# ===== HERO =====
st.markdown("""
<div class="hero">
    <div class="eyebrow">INDONESIA · ECONOMIC DATA · 1961—2017</div>
    <h1>NUSA Economic<br>Intelligence.</h1>
    <p>
        Explore Indonesia's economic growth through numerical
        simulation. Adjust model parameters, analyze historical
        observations, and compare Euler approximations in real time.
    </p>
    <div class="pill">● &nbsp; INTERACTIVE EULER SIMULATION</div>
</div>
""", unsafe_allow_html=True)


# ===== METRICS =====
st.markdown('<div class="section-label">01 / DATA OVERVIEW</div>', unsafe_allow_html=True)
st.markdown('<div class="section-title">Economic Snapshot</div>', unsafe_allow_html=True)

cols = st.columns(4)
metrics = [
    ("INITIAL GDP GROWTH", f"{y0:.2f}%", f"YEAR {int(years[0])}"),
    ("LATEST GDP GROWTH", f"{actual[-1]:.2f}%", f"YEAR {int(years[-1])}"),
    ("ROOT MSE", f"{rmse:.3f}", "SIMULATION ERROR"),
    ("MEAN ABSOLUTE ERROR", f"{mae:.3f}", "AVERAGE ERROR")
]

for col, item in zip(cols, metrics):
    with col:
        st.markdown(f"""
        <div class="metric">
            <div class="metric-label">{item[0]}</div>
            <div class="metric-value">{item[1]}</div>
            <div class="metric-note">{item[2]}</div>
        </div>
        """, unsafe_allow_html=True)


# ===== TABS =====
tab1, tab2, tab3 = st.tabs([
    "◈  DASHBOARD",
    "▤  DATA EXPLORER",
    "ⓘ  ABOUT THE MODEL"
])


# ===== DASHBOARD =====
with tab1:
    st.markdown('<div class="section-label">02 / PERFORMANCE ANALYTICS</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Actual Data vs Euler Simulation</div>', unsafe_allow_html=True)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=years, y=actual,
        name="Actual Data",
        mode="lines+markers",
        line=dict(color="#55d9ff", width=3),
        marker=dict(size=5)
    ))

    fig.add_trace(go.Scatter(
        x=years, y=simulation,
        name="Euler Simulation",
        mode="lines",
        line=dict(color="#a48aff", width=3, dash="dash")
    ))

    fig.update_layout(
        template="plotly_dark",
        height=470,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(8,17,30,0.5)",
        margin=dict(l=15,r=15,t=35,b=15),
        xaxis_title="YEAR",
        yaxis_title="GDP GROWTH (%)",
        hovermode="x unified",
        legend=dict(orientation="h",y=1.12),
        font=dict(color="#dce8f7"),
        xaxis=dict(gridcolor="#26364b"),
        yaxis=dict(gridcolor="#26364b")
    )

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo":False})
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-label">03 / LIVE PARAMETERS</div>', unsafe_allow_html=True)
    p1,p2,p3 = st.columns(3)
    p1.metric("Parameter a", f"{a:.2f}")
    p2.metric("Parameter b", f"{b:.2f}")
    p3.metric("Step size", f"{h:.1f}")

    st.info(
        "Model ini merupakan pendekatan matematis sederhana. "
        "Fluktuasi ekonomi tahunan tidak seluruhnya dapat ditangkap model."
    )


# ===== DATA EXPLORER =====
with tab2:
    st.markdown('<div class="section-label">04 / HISTORICAL OBSERVATIONS</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Dataset Explorer</div>', unsafe_allow_html=True)

    results = df.copy()
    results["Euler Simulation"] = simulation
    results["Error"] = actual - simulation

    st.dataframe(results, use_container_width=True, hide_index=True)

    st.download_button(
        "↓ Download Simulation Results",
        results.to_csv(index=False).encode("utf-8"),
        "hasil_simulasi_euler.csv",
        "text/csv"
    )


# ===== ABOUT =====
with tab3:
    st.markdown('<div class="section-label">05 / NUMERICAL FOUNDATION</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Euler Method</div>', unsafe_allow_html=True)

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown("### Differential Equation")
    st.latex(r"\frac{dG}{dt}=a-bG")

    st.markdown("### Euler Approximation")
    st.latex(r"G_{n+1}=G_n+h(a-bG_n)")

    st.markdown("### Parameter Description")
    st.write("**G** — Annual GDP growth rate.")
    st.write("**a** — Growth constant.")
    st.write("**b** — Adjustment coefficient.")
    st.write("**h** — Time step.")
    st.write(
        "Metode Euler memperkirakan nilai berikutnya "
        "berdasarkan kemiringan fungsi pada titik saat ini."
    )
    st.markdown('</div>', unsafe_allow_html=True)


# ===== FOOTER =====
st.markdown("""
<div style="text-align:center;padding:35px 0 10px;color:#71839d;
font-size:11px;letter-spacing:2px;">
NUSA ECONOMIC INTELLIGENCE · NUMERICAL SIMULATION
</div>
""", unsafe_allow_html=True)
