"""Deep hedging demo v3.   Run:  streamlit run app.py
Nav bar, dark (Taupe) palette only.
Needs checkpoints/*.pt and results/sweep.json. All results are on SIMULATED markets.
"""
import glob
import json
import os
from string import Template

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
from plotly.subplots import make_subplots

import benchmarks as bm
from checkpoint import load_checkpoint, standard_policies
from features import make_features
from market.simulators import simulate_gbm

CK_DIR, SWEEP_FILE = "checkpoints", os.path.join("results", "sweep.json")
COL = {"No hedge": "#6b7280", "BS delta": "#38bdf8", "Whalley-Wilmott": "#34d399", "Deep hedge": "#ff4d6d"}  # chart colours kept
PAGES = {
    "Overview": ("home", "What this project is, the headline result, and its limits"),
    "Compare": ("bar_chart", "How profit and loss are distributed under each strategy"),
    "Replay": ("play_circle", "Follow one simulated path, day by day"),
    "Risk vs cost": ("show_chart", "How each strategy's risk changes as trading costs rise"),
    "Network": ("psychology", "Look inside the neural network and the policy it learned"),
}
PAL = {
    "Taupe": dict(bg="#252323", surface="rgba(112,121,140,.18)", border="rgba(112,121,140,.65)", text="#F5F1ED",
                  muted="rgba(218,210,188,.85)", accent="#A99985", hi="#DAD2BC", hi_text="#252323", grid="#3a3737",
                  tmpl="plotly_dark", heat=[[0, "#252323"], [0.5, "#70798C"], [1, "#DAD2BC"]],
                  div=[[0, "#70798C"], [0.5, "#252323"], [1, "#DAD2BC"]]),
}
P = PAL["Taupe"]

st.set_page_config(page_title="Deep Hedging", layout="wide", initial_sidebar_state="collapsed")
st.markdown(Template("""<style>
.stApp {background:$bg}
[data-testid="stHeader"] {background:transparent}
[data-testid="stSidebar"], [data-testid="collapsedControl"] {display:none}
.block-container {padding-top:1rem; max-width:1250px}
.stApp :is(p, span, label, h1, h2, h3, h4, li, small, div[data-testid="stCaptionContainer"]) {color:$text}
[data-testid="stTickBarMin"], [data-testid="stTickBarMax"], [data-testid="stMetricValue"] {color:$text}
.hero h1 {font-size:3rem; margin:0; background:linear-gradient(90deg,$text,$accent);
          -webkit-background-clip:text; -webkit-text-fill-color:transparent}
.hero p {font-size:1.1rem; max-width:850px; color:$muted}
.brand {font-weight:700; letter-spacing:.05em; font-size:1.15rem; color:$text}
.pagedesc {text-align:center; color:$muted; margin:.5rem 0 1.2rem 0; font-size:.95rem}
.st-key-nav {border-bottom:1px solid $border; padding:.2rem 0 .6rem 0}
.st-key-nav [data-testid="stBaseButton-secondary"] {background:transparent; border:1px solid transparent}
.st-key-nav [data-testid="stBaseButton-secondary"]:hover {border-color:$border}
.st-key-nav [data-testid="stBaseButton-primary"] {background:$hi; border:1px solid $border}
.st-key-nav button p {color:$text}
.st-key-nav [data-testid="stBaseButton-primary"] p {color:$hi_text}
</style>""").substitute(P), unsafe_allow_html=True)


# ------------------------------------------------------------------ helpers
def rgba(h, a):
    h = h.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def style(fig, h=450):
    fig.update_layout(template=P["tmpl"], paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=P["text"]), height=h, hovermode="x unified",
                      margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=1.1))
    fig.update_xaxes(gridcolor=P["grid"])
    fig.update_yaxes(gridcolor=P["grid"])
    return fig


@st.cache_resource
def load_all():
    out = {}
    for p in sorted(glob.glob(os.path.join(CK_DIR, "*.pt"))):
        ck = load_checkpoint(p)
        out[ck["config"]["c"]] = ck
    return out


@st.cache_data(show_spinner="Simulating hedges...")
def pnls_for(c, n_paths, seed):
    ck = load_all()[c]
    cfg = ck["config"]
    torch.manual_seed(seed)
    sim = simulate_gbm(n_paths, sigma=cfg["sigma"])
    S, V = sim["S"][:, :, 0], sim["V"]
    with torch.no_grad():
        return {n: bm.hedge_pnl(S, p, cfg["K"], cfg["T"], c=c, V=V).numpy()
                for n, p in standard_policies(ck).items()}


@st.cache_data
def paths(n, seed, sigma):
    torch.manual_seed(seed)
    out = simulate_gbm(n, sigma=sigma)
    return out["S"][:, :, 0].numpy(), out["V"].numpy()


@st.cache_data
def sweep_stats():
    if not os.path.exists(SWEEP_FILE):
        return None
    d = json.load(open(SWEEP_FILE))["metrics"]
    return {c: {n: float(np.mean(v["entropic"])) for n, v in s.items()} for c, s in d.items()}


def cost_slider(cks, key):
    return st.select_slider("Transaction cost rate (one pretrained network per level)", options=sorted(cks),
                            format_func=lambda x: f"{x:.2%}", key=key)


# ------------------------------------------------------------------ pages
def page_overview(cks):
    st.markdown("""<div class="hero"><h1>Deep Hedging</h1>
<p>You sell a 30-day call option. To protect yourself you trade the stock every day, but every trade costs money.
We trained a neural network, purely by simulation, to choose those trades so the risk you carry after costs
is as small as possible, and compared it with the textbook rules.</p></div>""", unsafe_allow_html=True)
    st.write("")
    st.subheader("How it works")
    st.markdown("""
1. **Simulate**: thousands of random price paths for the stock, so we can test against known answers.
2. **Decide**: each day the network sees the stock price, time left and its current holding, and outputs how many shares to hold.
3. **Score and learn**: final profit or loss is scored with a risk measure that penalises bad outcomes, and gradients adjust the network. Repeat.
""")
    st.subheader("The four strategies compared")
    st.markdown("\n".join(f'- <span style="color:{COL[n]}">●</span> **{n}**: {d}' for n, d in [
        ("No hedge", "does nothing. Shows how risky the option is on its own."),
        ("BS delta", "the textbook rule: hold the Black-Scholes amount every day. Ignores trading costs."),
        ("Whalley-Wilmott", "a practitioner rule: only trade when the holding drifts outside a band."),
        ("Deep hedge", "the neural network, trained by simulation to minimise risk after costs.")]),
        unsafe_allow_html=True)

    stats = sweep_stats()
    if stats:
        ks = sorted(stats, key=float)
        hi, lo = ks[-1], ks[0]
        st.subheader("Headline result (risk-adjusted price, lower is better)")
        m1, m2, m3 = st.columns(3)
        d, bs, ww = stats[hi]["Deep hedge"], stats[hi]["BS delta"], stats[hi]["Whalley-Wilmott"]
        m1.metric(f"Deep hedge at {float(hi):.1%} cost", f"{d:.3f}", f"{d / bs - 1:+.1%} vs BS delta", delta_color="inverse")
        m2.metric(f"Deep hedge at {float(hi):.1%} cost", f"{d:.3f}", f"{d / ww - 1:+.1%} vs Whalley-Wilmott", delta_color="inverse")
        z = stats[lo]
        m3.metric(f"At {float(lo):.0%} cost (sanity check)", f"{z['Deep hedge']:.3f}",
                  f"{z['Deep hedge'] - z['BS delta']:+.3f} vs BS delta", delta_color="off")

    st.subheader("Limits: read before drawing conclusions")
    st.markdown("""
- Everything is **simulated** (Black-Scholes dynamics, volatility known to every strategy). Real-market performance is untested.
- Each network is trained for one cost level and one risk measure. The cost slider switches between pretrained networks.
- The Whalley-Wilmott benchmark uses one fixed tuning (gamma = 1) at every cost level.
- A 1% cost rate is very high for a liquid stock. Gains at realistic costs (about 0.1%) are small.
- Zero interest rates, European options only.
- Research code, not trading advice.
""")


def page_compare(cks):
    c = cost_slider(cks, "cc")
    col1, col2, col3 = st.columns(3)
    n = col1.slider("Simulated paths", 5_000, 100_000, 20_000, 5_000)
    seed = int(col2.number_input("Seed", 0, 10_000, 123))
    show = col3.checkbox("Show 'No hedge'", False)
    pn = pnls_for(c, n, seed)
    core = np.concatenate([v for k, v in pn.items() if k != "No hedge"])
    bins = np.linspace(*np.percentile(core, [0.5, 99.5]), 90)
    fig = go.Figure()
    for name, v in pn.items():
        if name == "No hedge" and not show:
            continue
        dens, e = np.histogram(v, bins=bins, density=True)
        fig.add_scatter(x=(e[:-1] + e[1:]) / 2, y=dens, name=name, fill="tozeroy",
                        line=dict(color=COL[name], shape="spline", width=2.5), fillcolor=rgba(COL[name], 0.18))
    fig.update_layout(xaxis_title="Terminal P&L (premium not included)", yaxis_title="Density")
    st.plotly_chart(style(fig), use_container_width=True)
    df = pd.DataFrame({k: bm.summarize(torch.from_numpy(v), 0.95) for k, v in pn.items()}).T
    st.dataframe(df.rename(columns={"mean": "Mean", "std": "Std", "VaR": "VaR95", "CVaR": "CVaR95"}).style.format("{:.4f}"))
    st.caption("Narrower is more predictable. Means are about minus the option price because the premium is excluded.")


@torch.no_grad()
def replay(policy, S_path, V_path, cfg):
    S, V = torch.from_numpy(S_path[None, :]), torch.from_numpy(V_path[None, :])
    n, T, c = cfg["n_mkt_steps"], cfg["T"], cfg["c"]
    prev, cum, pos, cost = torch.zeros(1), 0.0, [], []
    for k in range(n):
        d = policy(S[:, k], T - k * T / n, prev, V[:, k])
        cum += float(c * S[0, k] * (d - prev).abs()[0])
        pos.append(float(d[0]))
        cost.append(cum)
        prev = d
    return pos, cost


def page_replay(cks):
    c = cost_slider(cks, "rc")
    ck = cks[c]
    cfg = ck["config"]
    S, V = paths(2000, 7, cfg["sigma"])
    idx = st.slider("Path number", 0, 1999, 0)
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                        subplot_titles=("Stock price", "Hedge position (shares)", "Cumulative trading cost"))
    days = list(range(cfg["n_mkt_steps"] + 1))
    fig.add_scatter(x=days, y=S[idx], name="Stock", line_color=P["text"], row=1, col=1)
    for name, pol in standard_policies(ck).items():
        if name == "No hedge":
            continue
        pos, cost = replay(pol, S[idx], V[idx], cfg)
        fig.add_scatter(x=days[:-1], y=pos, name=name, line=dict(color=COL[name], shape="hv"), row=2, col=1)
        fig.add_scatter(x=days[:-1], y=cost, name=name, showlegend=False, line=dict(color=COL[name]), row=3, col=1)
    fig.update_xaxes(title_text="Day", row=3, col=1)
    st.plotly_chart(style(fig, 780), use_container_width=True)
    st.caption("Higher costs make a good policy hold steadier positions and pay less in total.")


def page_sweep():
    if not os.path.exists(SWEEP_FILE):
        st.warning("Run precompute_sweep.py first.")
        return
    data = json.load(open(SWEEP_FILE))["metrics"]
    metric = st.radio("Risk metric", ["entropic", "cvar95"], horizontal=True,
                      format_func=lambda m: "Entropic risk (trained on)" if m == "entropic" else "CVaR 95%")
    costs = sorted(data, key=float)
    fig = go.Figure()
    for name in next(iter(data.values())):
        if name == "No hedge":
            continue
        arr = [np.array(data[c][name][metric]) for c in costs]
        fig.add_scatter(x=[float(c) * 100 for c in costs], y=[a.mean() for a in arr], name=name, mode="lines+markers",
                        error_y=dict(type="data", array=[a.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else 0 for a in arr]),
                        line=dict(color=COL[name], shape="spline", smoothing=0.8, width=3), marker=dict(size=9))
    fig.update_layout(xaxis_title="Cost rate (%)", yaxis_title="Risk-adjusted price (lower is better)")
    st.plotly_chart(style(fig, 500), use_container_width=True)
    st.caption("Markers are real evaluated points; the curve between them is only smoothed. "
               "Error bars: standard error across seeds.")


def grid(a):
    side = int(round(len(a) ** 0.5))
    return a.reshape(side, side) if side * side == len(a) else a[None, :]


def page_network(cks):
    c = cost_slider(cks, "nc")
    ck = cks[c]
    cfg, model = ck["config"], ck["model"]
    K, T = cfg["K"], cfg["T"]
    c1, c2, c3 = st.columns(3)
    S0 = c1.slider("Stock price", 90.0, 110.0, 100.0, 0.5)
    days = c2.slider("Days to expiry", 1, cfg["n_mkt_steps"], 15)
    prev = c3.slider("Current holding (shares)", 0.0, 1.0, 0.5, 0.01)
    tau = days / 365
    s, p = torch.tensor([S0]), torch.tensor([prev])

    with torch.no_grad():
        outs = {n: float(pol(s, tau, p, None)[0]) for n, pol in standard_policies(ck).items() if n != "No hedge"}
        h = make_features(s, tau, p if cfg["use_prev"] else None, K, T, cfg["s_scale"])
        x, acts = h[0].numpy(), []
        for layer in model.net:
            h = layer(h)
            if isinstance(layer, torch.nn.ReLU):
                acts.append(h[0].numpy())
    m = st.columns(4)
    m[0].metric("Network target", f"{outs['Deep hedge']:.3f}", f"trade {outs['Deep hedge'] - prev:+.3f}", delta_color="off")
    m[1].metric("BS delta", f"{outs['BS delta']:.3f}")
    m[2].metric("Whalley-Wilmott", f"{outs['Whalley-Wilmott']:.3f}")
    m[3].metric("Current holding", f"{prev:.3f}")

    st.subheader("What happens inside, for this exact state")
    cols = st.columns([1, 2, 2, 1])
    fx = go.Figure(go.Bar(x=["log-moneyness", "time left", "holding"][: len(x)], y=x, marker_color=P["accent"]))
    cols[0].caption("Input features")
    cols[0].plotly_chart(style(fx, 260).update_layout(hovermode="closest"), use_container_width=True)
    for i, a in enumerate(acts):
        f = go.Figure(go.Heatmap(z=grid(a), colorscale=P["heat"], showscale=False))
        f.update_yaxes(autorange="reversed", visible=False)
        f.update_xaxes(visible=False)
        cols[i + 1].caption(f"Hidden layer {i + 1}: {len(a)} units, {(a > 0).mean():.0%} active (darkest = off)")
        cols[i + 1].plotly_chart(style(f, 260).update_layout(hovermode="closest"), use_container_width=True)
    cols[3].caption("Output (shares)")
    cols[3].metric("", f"{outs['Deep hedge']:.3f}")

    st.subheader("The policy it learned: trade size at every state")
    Sg, Pg = np.linspace(92, 108, 70), np.linspace(0, 1, 70)
    SS, PP = np.meshgrid(Sg, Pg)
    with torch.no_grad():
        st_ = torch.tensor(SS.ravel(), dtype=torch.float32)
        pt_ = torch.tensor(PP.ravel(), dtype=torch.float32)
        new = ck["policy"](st_, tau, pt_, None).numpy().reshape(SS.shape)
        bs = bm.bs_delta_policy(K, cfg["sigma"])(torch.tensor(Sg, dtype=torch.float32), tau, None).numpy()
    fig = go.Figure(go.Heatmap(x=Sg, y=Pg, z=new - PP, colorscale=P["div"], zmid=0, colorbar=dict(title="Trade")))
    fig.add_scatter(x=Sg, y=bs, name="BS delta", line=dict(color=P["text"], dash="dash"))
    fig.update_layout(xaxis_title="Stock price", yaxis_title="Current holding")
    st.plotly_chart(style(fig, 480).update_layout(hovermode="closest"), use_container_width=True)
    st.caption("The neutral centre colour means no trade. The band around the dashed BS-delta line is the no-trade "
               "region the network discovered by itself; it widens as costs rise (try the cost slider).")
    with st.expander("Model card: how this network was trained"):
        st.json(cfg)


# ------------------------------------------------------------------ main
cks = load_all()
if not cks:
    st.error("No checkpoints in ./checkpoints. Run train_models.py first.")
    st.stop()

if "page" not in st.session_state:
    st.session_state.page = "Overview"


def go_to(name):
    st.session_state.page = name


with st.container(key="nav"):
    cols = st.columns([1.8] + [1] * len(PAGES), vertical_alignment="center")
    cols[0].markdown('<div class="brand">DEEP HEDGING</div>', unsafe_allow_html=True)
    for col, (name, (icon, desc)) in zip(cols[1:], PAGES.items()):
        col.button(f":material/{icon}: {name}", key=f"nav_{name}", on_click=go_to, args=(name,),
                   type="primary" if st.session_state.page == name else "secondary",
                   use_container_width=True, help=desc)
st.markdown(f'<div class="pagedesc">{PAGES[st.session_state.page][1]}</div>', unsafe_allow_html=True)

{"Overview": lambda: page_overview(cks), "Compare": lambda: page_compare(cks), "Replay": lambda: page_replay(cks),
 "Risk vs cost": page_sweep, "Network": lambda: page_network(cks)}[st.session_state.page]()
