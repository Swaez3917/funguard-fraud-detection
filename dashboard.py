import os
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
from datetime import datetime
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(
    page_title="FinGuard AI • Fraud Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

REQUIRED_COLUMNS = [
    "amount_inr",
    "channel",
    "hour_of_day",
    "tx_count_last_1hr",
    "distance_from_home_km",
    "account_age_days",
    "is_international",
    "device_changed",
]

APP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* Force rich modern dark-indigo mesh background across all Streamlit layers */
.stApp,
[data-testid="stAppViewContainer"] {
    background-color: #0B1120 !important;
    background-image:
        radial-gradient(circle at 12% 0%, rgba(99, 102, 241, 0.22) 0%, transparent 42%),
        radial-gradient(circle at 88% 8%, rgba(14, 165, 233, 0.15) 0%, transparent 38%),
        radial-gradient(circle at 50% 100%, rgba(16, 185, 129, 0.08) 0%, transparent 45%) !important;
    background-attachment: fixed !important;
    color: #F8FAFC !important;
}

[data-testid="stMain"],
[data-testid="stHeader"] {
    background: transparent !important;
}

/* Sleek Glass Sidebar */
[data-testid="stSidebar"] {
    background-color: #0F172A !important;
    border-right: 1px solid rgba(148, 163, 184, 0.14) !important;
}

[data-testid="stSidebar"] * {
    color: #E2E8F0;
}

.block-container {
    padding-top: 1.8rem;
    padding-bottom: 3rem;
    max-width: 1220px;
}

/* Crisp Input Contrast Lock */
label, [data-testid="stWidgetLabel"] p, .stCheckbox label p {
    color: #CBD5E1 !important;
    font-weight: 500 !important;
    font-size: 13.5px !important;
}

[data-baseweb="input"] input,
[data-baseweb="base-input"],
[data-baseweb="select"] > div {
    background-color: #0B1221 !important;
    color: #F8FAFC !important;
    border-color: rgba(148, 163, 184, 0.24) !important;
    border-radius: 10px !important;
}

button[data-testid="stNumberInputStepDown"],
button[data-testid="stNumberInputStepUp"] {
    background-color: #1E293B !important;
    color: #F8FAFC !important;
    border-color: rgba(148, 163, 184, 0.2) !important;
}

/* Elevated Form Card */
div[data-testid="stForm"] {
    background: rgba(17, 24, 39, 0.82) !important;
    backdrop-filter: blur(14px);
    border: 1px solid rgba(148, 163, 184, 0.16) !important;
    border-radius: 18px !important;
    padding: 22px 24px !important;
    box-shadow: 0 14px 35px rgba(0, 0, 0, 0.35);
}

/* Primary Action Buttons */
div.stFormSubmitButton > button,
div.stDownloadButton > button[kind="primary"] {
    background: linear-gradient(135deg, #6366F1 0%, #3B82F6 100%) !important;
    color: #FFFFFF !important;
    font-weight: 700 !important;
    font-size: 14.5px !important;
    border: none !important;
    border-radius: 11px !important;
    padding: 0.65rem 1.2rem !important;
    box-shadow: 0 8px 22px rgba(99, 102, 241, 0.32) !important;
    transition: transform 0.16s ease, box-shadow 0.16s ease !important;
}

div.stFormSubmitButton > button:hover,
div.stDownloadButton > button[kind="primary"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 12px 28px rgba(99, 102, 241, 0.45) !important;
}

/* Secondary / Preset Buttons */
div.stButton > button,
div.stDownloadButton > button:not([kind="primary"]) {
    background: rgba(17, 24, 39, 0.85) !important;
    border: 1px solid rgba(148, 163, 184, 0.22) !important;
    color: #E2E8F0 !important;
    border-radius: 11px !important;
    font-size: 13px !important;
    font-weight: 600 !important;
    padding: 0.5rem 0.9rem !important;
    transition: all 0.16s ease !important;
}

div.stButton > button:hover,
div.stDownloadButton > button:not([kind="primary"]):hover {
    border-color: #818CF8 !important;
    background: rgba(99, 102, 241, 0.14) !important;
    color: #FFFFFF !important;
}

/* KPI Metric Cards */
div[data-testid="stMetric"] {
    background: rgba(17, 24, 39, 0.85) !important;
    border: 1px solid rgba(148, 163, 184, 0.16) !important;
    border-radius: 15px !important;
    padding: 16px 20px !important;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.22);
}

div[data-testid="stMetricLabel"] p {
    color: #94A3B8 !important;
    font-size: 12.5px !important;
    font-weight: 600 !important;
}

div[data-testid="stMetricValue"] {
    font-family: 'JetBrains Mono', monospace !important;
    color: #F8FAFC !important;
    font-weight: 700 !important;
}

/* Sidebar Navigation Pills */
[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 6px;
}

[data-testid="stSidebar"] div[role="radiogroup"] label {
    background: rgba(30, 41, 59, 0.45);
    border: 1px solid rgba(148, 163, 184, 0.12);
    border-radius: 10px;
    padding: 9px 12px !important;
    transition: all 0.15s ease;
}

[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: rgba(99, 102, 241, 0.18);
    border-color: rgba(129, 140, 248, 0.4);
}

.section-kicker {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #818CF8;
    margin-bottom: 10px;
}
[data-testid="stDeployButton"],
#MainMenu,
footer {
    display: none !important;
}
</style>
"""


def format_inr(amount: float) -> str:
    """Format numbers in Indian numbering (e.g., ₹1,45,000.00)."""
    s = f"{amount:.2f}"
    integer_part, decimal_part = s.split(".")
    if len(integer_part) > 3:
        last3 = integer_part[-3:]
        rest = integer_part[:-3]
        parts = []
        while len(rest) > 2:
            parts.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            parts.append(rest)
        integer_part = ",".join(reversed(parts)) + "," + last3
    return f"₹{integer_part}.{decimal_part}"


def format_hour_ampm(hour: int) -> str:
    """Convert 24-hour integer (0–23) to 12-hour AM/PM format."""
    if hour == 0:
        return "12:00 AM"
    elif hour < 12:
        return f"{hour}:00 AM"
    elif hour == 12:
        return "12:00 PM"
    return f"{hour - 12}:00 PM"


@st.cache_resource
def load_model():
    model_path = os.path.join(BASE_DIR, "models", "rf_fraud_pipeline.joblib")
    if not os.path.exists(model_path):
        return None
    model = joblib.load(model_path)
    model.named_steps["classifier"].n_jobs = 1
    return model


def init_state():
    defaults = {
        "in_amount": 65000.0,
        "in_channel": "UPI",
        "in_hour": 2,
        "in_tx_1hr": 0,
        "in_age_yrs": 2.0,
        "in_dist_km": 20.0,
        "in_intl": False,
        "in_device": False,
        "scan_history": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def apply_preset(amount, channel, hour, tx_1hr, age_yrs, dist_km, intl, device):
    st.session_state["in_amount"] = float(amount)
    st.session_state["in_channel"] = channel
    st.session_state["in_hour"] = int(hour)
    st.session_state["in_tx_1hr"] = int(tx_1hr)
    st.session_state["in_age_yrs"] = float(age_yrs)
    st.session_state["in_dist_km"] = float(dist_km)
    st.session_state["in_intl"] = bool(intl)
    st.session_state["in_device"] = bool(device)


def classify_action(
    amount_inr: float,
    prob: float,
    min_alert_inr: float = 50000.0,
    otp_cutoff: float = 0.40,
    block_cutoff: float = 0.70,
) -> tuple[str, str]:
    if amount_inr <= min_alert_inr:
        return f"Safe (≤ ₹{int(min_alert_inr):,})", "APPROVE"
    if prob >= block_cutoff:
        return "High Risk", "BLOCK & ALERT"
    if prob >= otp_cutoff:
        return "Medium Risk", "STEP-UP AUTH (OTP)"
    return "Low Risk", "APPROVE"


def render_page_banner(title: str, subtitle: str, min_alert_inr: float):
    html = (
        '<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:14px; '
        'background:linear-gradient(135deg, rgba(30,41,59,0.75) 0%, rgba(15,23,42,0.92) 100%); '
        'border:1px solid rgba(129,140,248,0.25); border-radius:18px; padding:22px 26px; margin-bottom:22px; '
        'box-shadow:0 16px 40px rgba(0,0,0,0.35);">'
        '<div>'
        f'<h1 style="font-size:26px; font-weight:800; color:#FFFFFF; letter-spacing:-0.02em; margin:0;">{title}</h1>'
        f'<p style="font-size:14px; color:#94A3B8; margin:4px 0 0 0;">{subtitle}</p>'
        '</div>'
        '<div style="display:flex; align-items:center; gap:10px; background:rgba(15,23,42,0.8); '
        'border:1px solid rgba(52,211,153,0.35); border-radius:999px; padding:7px 14px;">'
        '<span style="width:8px; height:8px; border-radius:50%; background:#10B981; box-shadow:0 0 8px #10B981;"></span>'
        f'<span style="font-family:JetBrains Mono, monospace; font-size:12px; color:#E2E8F0; font-weight:600;">'
        f'ACTIVE POLICY &nbsp;•&nbsp; ALERTS &gt; {format_inr(min_alert_inr).replace(".00", "")}</span>'
        '</div>'
        '</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_verdict_card(tx: dict, prob_pct: float, min_alert_inr: float, otp_pct: int, block_pct: int):
    amt = tx["amount_inr"]
    if amt <= min_alert_inr:
        accent, tint = "#10B981", "rgba(16, 185, 129, 0.14)"
        badge = f"APPROVED • WITHIN {format_inr(min_alert_inr).replace('.00', '')} LIMIT"
        detail = "Within safe threshold. Real risk probability is tracked below without interrupting checkout."
    elif prob_pct >= block_pct:
        accent, tint = "#F43F5E", "rgba(244, 63, 94, 0.16)"
        badge = "BLOCK & ALERT • HIGH RISK"
        detail = "High fraud likelihood above threshold. Freeze transaction and trigger instant security alert."
    elif prob_pct >= otp_pct:
        accent, tint = "#F59E0B", "rgba(245, 158, 11, 0.16)"
        badge = "STEP-UP VERIFICATION • MEDIUM RISK"
        detail = "Elevated anomaly score. Require OTP or biometric confirmation before settlement."
    else:
        accent, tint = "#10B981", "rgba(16, 185, 129, 0.14)"
        badge = "APPROVED • LOW RISK"
        detail = "Transaction matches legitimate customer behavior and clears automated screening."

    arc_len = 251.33
    dash_offset = arc_len * (1.0 - min(max(prob_pct, 0.0), 100.0) / 100.0)
    channel_label = tx["channel"].replace("_", " ")
    time_label = format_hour_ampm(tx["hour_of_day"])
    age_yrs = tx["account_age_days"] / 365

    html = (
        f'<div style="background:linear-gradient(145deg, rgba(17,24,39,0.95) 0%, rgba(15,23,42,0.98) 60%, {tint} 100%); '
        f'border:1px solid rgba(148,163,184,0.18); border-top:3px solid {accent}; border-radius:18px; '
        f'padding:22px 24px; margin-bottom:16px; box-shadow:0 18px 40px rgba(0,0,0,0.4);">'
        f'<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:16px;">'
        f'<span style="font-family:JetBrains Mono, monospace; font-size:11.5px; color:#94A3B8; letter-spacing:0.08em;">PAYMENT RAIL // <strong style="color:#FFFFFF;">{channel_label}</strong></span>'
        f'<span style="font-family:JetBrains Mono, monospace; font-size:11px; font-weight:700; color:{accent}; background:rgba(11,17,32,0.75); border:1px solid {accent}; padding:4px 12px; border-radius:999px;">{badge}</span>'
        f'</div>'
        f'<div style="display:flex; justify-content:space-between; align-items:center; gap:16px; flex-wrap:wrap;">'
        f'<div style="flex:1; min-width:200px;">'
        f'<div style="font-size:12px; color:#94A3B8; font-weight:600; text-transform:uppercase; letter-spacing:0.05em;">Transaction Value</div>'
        f'<div style="font-family:JetBrains Mono, monospace; font-size:34px; font-weight:700; color:#FFFFFF; letter-spacing:-0.02em; margin-top:2px;">{format_inr(amt)}</div>'
        f'<p style="font-size:13.5px; color:#CBD5E1; margin:10px 0 0 0; line-height:1.5;">{detail}</p>'
        f'</div>'
        f'<div style="text-align:center;">'
        f'<svg width="116" height="116" viewBox="0 0 100 100">'
        f'<circle cx="50" cy="50" r="40" fill="none" stroke="rgba(148,163,184,0.16)" stroke-width="8" />'
        f'<circle cx="50" cy="50" r="40" fill="none" stroke="{accent}" stroke-width="8" stroke-linecap="round" '
        f'stroke-dasharray="{arc_len:.2f}" stroke-dashoffset="{dash_offset:.2f}" transform="rotate(-90 50 50)" />'
        f'<text x="50" y="48" text-anchor="middle" fill="#FFFFFF" font-family="JetBrains Mono, monospace" font-size="16" font-weight="700">{prob_pct:.1f}%</text>'
        f'<text x="50" y="63" text-anchor="middle" fill="#94A3B8" font-family="Plus Jakarta Sans, sans-serif" font-size="7.5" font-weight="600" letter-spacing="1">RISK SCORE</text>'
        f'</svg>'
        f'</div>'
        f'</div>'
        f'<div style="display:grid; grid-template-columns:repeat(3, 1fr); gap:12px; margin-top:16px; padding-top:14px; border-top:1px solid rgba(148,163,184,0.14);">'
        f'<div><div style="font-size:11px; color:#94A3B8;">TIME</div><div style="font-family:JetBrains Mono, monospace; font-size:13px; color:#F8FAFC; font-weight:600; margin-top:2px;">{time_label}</div></div>'
        f'<div><div style="font-size:11px; color:#94A3B8;">DISTANCE</div><div style="font-family:JetBrains Mono, monospace; font-size:13px; color:#F8FAFC; font-weight:600; margin-top:2px;">{tx["distance_from_home_km"]:.1f} km</div></div>'
        f'<div><div style="font-size:11px; color:#94A3B8;">ACCOUNT AGE</div><div style="font-family:JetBrains Mono, monospace; font-size:13px; color:#F8FAFC; font-weight:600; margin-top:2px;">{age_yrs:.1f} yrs</div></div>'
        f'</div>'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_signal_tiles(tx: dict, min_alert_inr: float):
    signals = [
        (
            "#F43F5E" if tx["amount_inr"] > min_alert_inr else "#10B981",
            "Amount Policy",
            f"Above {format_inr(min_alert_inr).replace('.00', '')}" if tx["amount_inr"] > min_alert_inr else f"Within {format_inr(min_alert_inr).replace('.00', '')}",
        ),
        (
            "#F59E0B" if 1 <= tx["hour_of_day"] <= 4 else "#10B981",
            "Time Window",
            f"Late Night ({format_hour_ampm(tx['hour_of_day'])})" if 1 <= tx["hour_of_day"] <= 4 else f"Standard ({format_hour_ampm(tx['hour_of_day'])})",
        ),
        (
            "#F43F5E" if tx["tx_count_last_1hr"] >= 4 else "#10B981",
            "1-Hr Velocity",
            f"High ({tx['tx_count_last_1hr']} txns)" if tx["tx_count_last_1hr"] >= 4 else f"Normal ({tx['tx_count_last_1hr']} txns)",
        ),
        (
            "#F59E0B" if tx["distance_from_home_km"] > 100 else "#10B981",
            "Location Check",
            f"Far ({tx['distance_from_home_km']:.0f} km)" if tx["distance_from_home_km"] > 100 else f"Local ({tx['distance_from_home_km']:.0f} km)",
        ),
        (
            "#F43F5E" if tx["device_changed"] == 1 else "#10B981",
            "Device Trust",
            "Unrecognized Device" if tx["device_changed"] == 1 else "Trusted Device",
        ),
        (
            "#F43F5E" if tx["is_international"] == 1 else "#10B981",
            "Region",
            "International" if tx["is_international"] == 1 else "Domestic (India)",
        ),
    ]

    tiles = ""
    for color, title, status in signals:
        tiles += (
            f'<div style="background:rgba(17,24,39,0.85); border:1px solid rgba(148,163,184,0.14); '
            f'border-left:3px solid {color}; border-radius:12px; padding:11px 14px;">'
            f'<div style="font-size:11px; color:#94A3B8; font-weight:600; text-transform:uppercase; letter-spacing:0.04em;">{title}</div>'
            f'<div style="font-size:13.5px; color:#F8FAFC; font-weight:600; margin-top:2px;">{status}</div>'
            f'</div>'
        )
    st.markdown(f'<div style="display:grid; grid-template-columns:repeat(2, 1fr); gap:10px;">{tiles}</div>', unsafe_allow_html=True)


def plot_amount_sensitivity(pipeline, tx_data: dict, min_alert_inr: float, otp_pct: int, block_pct: int):
    """Plot how fraud probability changes from ₹5,000 to ₹2,00,000 for this exact transaction profile."""
    max_x = max(200000.0, tx_data["amount_inr"] * 1.25)
    amounts = np.linspace(5000, max_x, 45)
    sweep_df = pd.DataFrame([tx_data] * len(amounts))
    sweep_df["amount_inr"] = amounts
    probs_pct = pipeline.predict_proba(sweep_df)[:, 1] * 100

    curr_prob = float(pipeline.predict_proba(pd.DataFrame([tx_data]))[0][1]) * 100

    fig, ax = plt.subplots(figsize=(9.5, 3.0))
    fig.patch.set_facecolor("#111827")
    ax.set_facecolor("#111827")

    ax.plot(amounts / 1000, probs_pct, color="#6366F1", linewidth=2.4, label="Predicted Fraud Risk (%)")
    ax.fill_between(amounts / 1000, probs_pct, color="#6366F1", alpha=0.14)

    # Policy Thresholds
    ax.axvline(min_alert_inr / 1000, color="#10B981", linestyle="--", linewidth=1.4, label=f"Alert Limit (₹{int(min_alert_inr/1000)}k)")
    ax.axhline(otp_pct, color="#F59E0B", linestyle=":", linewidth=1.1, alpha=0.8, label=f"OTP ({otp_pct}%)")
    ax.axhline(block_pct, color="#F43F5E", linestyle=":", linewidth=1.1, alpha=0.8, label=f"Block ({block_pct}%)")

    # Current Transaction Marker
    ax.scatter([tx_data["amount_inr"] / 1000], [curr_prob], color="#FFFFFF", edgecolor="#6366F1", s=75, zorder=5, linewidth=2)
    ax.annotate(
        f"Current: {curr_prob:.1f}%",
        xy=(tx_data["amount_inr"] / 1000, curr_prob),
        xytext=(10, 8),
        textcoords="offset points",
        color="#FFFFFF",
        fontsize=8.5,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#1E293B", edgecolor="#6366F1", alpha=0.95),
    )

    ax.set_xlabel("Transaction Amount (₹ Thousands)", color="#94A3B8", fontsize=9)
    ax.set_ylabel("Fraud Risk (%)", color="#94A3B8", fontsize=9)
    ax.set_ylim(-4, 105)
    ax.tick_params(colors="#CBD5E1", labelsize=8.5)
    ax.grid(True, linestyle="--", alpha=0.14, color="#94A3B8")
    ax.legend(facecolor="#0F172A", edgecolor="#334155", labelcolor="#E2E8F0", fontsize=8, loc="upper left", ncol=4)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["bottom", "left"]:
        ax.spines[spine].set_color("#334155")

    plt.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def get_feature_importance_df(pipeline) -> pd.DataFrame:
    numeric_features = [
        "amount_inr", "hour_of_day", "tx_count_last_1hr",
        "distance_from_home_km", "account_age_days",
        "is_international", "device_changed",
    ]
    cat_transformer = pipeline.named_steps["preprocessor"].named_transformers_["cat"]
    ohe_cols = list(cat_transformer.get_feature_names_out(["channel"]))
    all_features = numeric_features + ohe_cols

    pretty_names = {
        "amount_inr": "Transaction Amount (₹)",
        "hour_of_day": "Time of Day",
        "tx_count_last_1hr": "1-Hr Transaction Velocity",
        "distance_from_home_km": "Distance from Home (km)",
        "account_age_days": "Account Age",
        "is_international": "International Flag",
        "device_changed": "Unrecognized Device",
        "channel_UPI": "Channel: UPI",
        "channel_IMPS": "Channel: IMPS",
        "channel_NEFT": "Channel: NEFT",
        "channel_DEBIT_CARD": "Channel: Debit Card",
        "channel_CREDIT_CARD": "Channel: Credit Card",
    }

    importances = pipeline.named_steps["classifier"].feature_importances_
    labels = [pretty_names.get(f, f) for f in all_features]
    df_imp = pd.DataFrame({"Feature": labels, "Importance": importances})
    return df_imp.sort_values(by="Importance", ascending=True).tail(8)


def create_sample_template() -> bytes:
    sample_df = pd.DataFrame([
        {
            "amount_inr": 12500.0, "channel": "UPI", "hour_of_day": 14,
            "tx_count_last_1hr": 0, "distance_from_home_km": 20.0,
            "account_age_days": 730, "is_international": 0, "device_changed": 0,
        },
        {
            "amount_inr": 75000.0, "channel": "IMPS", "hour_of_day": 2,
            "tx_count_last_1hr": 5, "distance_from_home_km": 210.0,
            "account_age_days": 30, "is_international": 0, "device_changed": 1,
        },
        {
            "amount_inr": 145000.0, "channel": "CREDIT_CARD", "hour_of_day": 3,
            "tx_count_last_1hr": 6, "distance_from_home_km": 650.0,
            "account_age_days": 20, "is_international": 1, "device_changed": 1,
        },
    ])
    return sample_df.to_csv(index=False).encode("utf-8")


# --- INIT ---
init_state()
st.markdown(APP_CSS, unsafe_allow_html=True)
pipeline = load_model()

# --- SIDEBAR ---
with st.sidebar:
    st.markdown(
        '<div style="display:flex; align-items:center; gap:12px; padding:6px 0 18px 0; '
        'border-bottom:1px solid rgba(148,163,184,0.16); margin-bottom:18px;">'
        '<div style="width:40px; height:40px; border-radius:11px; '
        'background:linear-gradient(135deg, #6366F1 0%, #3B82F6 100%); '
        'display:flex; align-items:center; justify-content:center; font-size:20px; font-weight:800; color:#FFFFFF;">₹</div>'
        '<div>'
        '<div style="font-size:17px; font-weight:800; color:#FFFFFF; line-height:1.1;">FinGuard AI</div>'
        '<div style="font-size:11.5px; color:#94A3B8;">Fraud Risk Console</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-kicker">Workspace</div>', unsafe_allow_html=True)
    page = st.radio(
        "Navigation",
        ["Live Risk Scanner", "Batch Statement Audit", "Model Intelligence"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown('<div class="section-kicker">Risk Policy Controls</div>', unsafe_allow_html=True)
    min_alert_inr = st.number_input(
        "Alert Threshold (₹)",
        min_value=0.0,
        value=50000.0,
        step=5000.0,
        help="Transactions at or below this amount are auto-approved while still showing their risk %.",
    )
    otp_pct = st.slider("Step-Up OTP Cutoff (%)", 10, 65, 40, step=5)
    block_pct = st.slider("Auto-Block Cutoff (%)", 50, 95, 70, step=5)

    st.markdown("---")
    st.caption("Model: Random Forest Classifier\n\nCurrency: Indian Rupee (₹ INR)")

# Guard against running from wrong folder
if pipeline is None:
    st.error("Model file `models/rf_fraud_pipeline.joblib` not found.")
    st.info("Run `cd banking_fraud_detection` and then `python train_model.py` before launching Streamlit.")
    st.stop()


# ==========================================
# PAGE 1: LIVE RISK SCANNER
# ==========================================
if page == "Live Risk Scanner":
    render_page_banner(
        "Live Transaction Risk Scanner",
        "Real-time fraud probability scoring with behavioral diagnostics and amount sensitivity analysis.",
        min_alert_inr,
    )

    st.markdown('<div class="section-kicker">Quick Test Presets</div>', unsafe_allow_html=True)
    p1, p2, p3 = st.columns(3)
    with p1:
        st.button(
            "Routine UPI Payment  •  ₹1,250",
            width="stretch",
            on_click=apply_preset,
            args=(1250.0, "UPI", 18, 0, 3.0, 20.0, False, False),
        )
    with p2:
        st.button(
            "Late-Night IMPS  •  ₹72,000",
            width="stretch",
            on_click=apply_preset,
            args=(72000.0, "IMPS", 2, 3, 1.5, 160.0, False, False),
        )
    with p3:
        st.button(
            "High-Risk Intl Card  •  ₹1,45,000",
            width="stretch",
            on_click=apply_preset,
            args=(145000.0, "CREDIT_CARD", 3, 6, 0.2, 540.0, True, True),
        )

    st.write("")
    col_left, col_right = st.columns([0.95, 1.15], gap="large")

    with col_left:
        st.markdown('<div class="section-kicker">01 // Transaction Parameters</div>', unsafe_allow_html=True)
        with st.form("tx_form"):
            amount_inr = st.number_input("Transaction Amount (₹)", min_value=1.0, step=1000.0, key="in_amount")
            channel = st.selectbox(
                "Payment Channel",
                ["UPI", "IMPS", "NEFT", "DEBIT_CARD", "CREDIT_CARD"],
                key="in_channel",
            )
            hour_of_day = st.select_slider(
                "Transaction Time",
                options=list(range(24)),
                format_func=format_hour_ampm,
                key="in_hour",
            )

            c1, c2 = st.columns(2)
            with c1:
                tx_count_last_1hr = st.number_input("Transactions in Last 1 Hr", min_value=0, step=1, key="in_tx_1hr")
                account_age_years = st.number_input("Account Age (Years)", min_value=0.1, step=0.5, key="in_age_yrs")
            with c2:
                distance_from_home_km = st.number_input("Distance from Home (km)", min_value=0.0, step=5.0, key="in_dist_km")

            chk1, chk2 = st.columns(2)
            with chk1:
                is_international = st.checkbox("International Transaction", key="in_intl")
            with chk2:
                device_changed = st.checkbox("New / Unrecognized Device", key="in_device")

            submitted = st.form_submit_button("Evaluate & Save to Log", width="stretch")

    with col_right:
        st.markdown('<div class="section-kicker">02 // Real-Time Risk Assessment</div>', unsafe_allow_html=True)

        tx_data = {
            "amount_inr": amount_inr,
            "channel": channel,
            "hour_of_day": hour_of_day,
            "tx_count_last_1hr": tx_count_last_1hr,
            "distance_from_home_km": distance_from_home_km,
            "account_age_days": int(round(account_age_years * 365)),
            "is_international": int(is_international),
            "device_changed": int(device_changed),
        }
        tx_df = pd.DataFrame([tx_data])
        prob = float(pipeline.predict_proba(tx_df)[0][1])
        prob_pct = prob * 100

        render_verdict_card(tx_data, prob_pct, min_alert_inr, otp_pct, block_pct)

        st.markdown('<div class="section-kicker" style="margin-top:14px;">03 // Behavioral Signal Matrix</div>', unsafe_allow_html=True)
        render_signal_tiles(tx_data, min_alert_inr)

        if submitted:
            tier, action = classify_action(amount_inr, prob, min_alert_inr, otp_pct / 100, block_pct / 100)
            st.session_state["scan_history"].insert(0, {
                "Evaluated At": datetime.now().strftime("%I:%M:%S %p"),
                "Amount": format_inr(amount_inr),
                "Channel": channel,
                "Txn Time": format_hour_ampm(hour_of_day),
                "Risk %": f"{prob_pct:.2f}%",
                "Tier": tier,
                "Decision": action,
            })
            st.toast(f"{action} • {format_inr(amount_inr)} ({prob_pct:.2f}% risk)")

    # What-If Sensitivity Curve
    st.markdown("---")
    st.markdown('<div class="section-kicker">04 // Amount Sensitivity Curve (What-If Simulator)</div>', unsafe_allow_html=True)
    plot_amount_sensitivity(pipeline, tx_data, min_alert_inr, otp_pct, block_pct)

    # Session Log
    if st.session_state["scan_history"]:
        st.markdown("---")
        h1, h2 = st.columns([5, 1])
        with h1:
            st.markdown('<div class="section-kicker">Session Evaluation History</div>', unsafe_allow_html=True)
        with h2:
            if st.button("Clear History", width="stretch"):
                st.session_state["scan_history"] = []
                st.rerun()
        st.dataframe(pd.DataFrame(st.session_state["scan_history"]), width="stretch", hide_index=True)


# ==========================================
# PAGE 2: BATCH STATEMENT AUDIT
# ==========================================
elif page == "Batch Statement Audit":
    render_page_banner(
        "Batch Bank Statement Audit",
        "Upload a CSV bank statement in Rupees to screen all transactions in bulk and export risk decisions.",
        min_alert_inr,
    )

    col_dl, col_up = st.columns([1, 2.5])
    with col_dl:
        st.download_button(
            label="Download Sample CSV Template",
            data=create_sample_template(),
            file_name="sample_inr_transactions.csv",
            mime="text/csv",
            width="stretch",
        )
    with col_up:
        uploaded_file = st.file_uploader("Upload CSV Statement", type=["csv"], label_visibility="collapsed")

    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)

            if "account_age_days" not in batch_df.columns and "account_age_years" in batch_df.columns:
                batch_df["account_age_days"] = (batch_df["account_age_years"] * 365).round().astype(int)

            missing_cols = [c for c in REQUIRED_COLUMNS if c not in batch_df.columns]
            if missing_cols:
                st.error(f"Missing required columns: {', '.join(missing_cols)}")
            else:
                probs = pipeline.predict_proba(batch_df[REQUIRED_COLUMNS])[:, 1]
                results_df = batch_df.copy()
                results_df["transaction_time"] = results_df["hour_of_day"].apply(format_hour_ampm)
                results_df["account_age_years"] = (results_df["account_age_days"] / 365).round(1)
                results_df["fraud_probability_pct"] = (probs * 100).round(2)

                actions = [
                    classify_action(amt, p, min_alert_inr, otp_pct / 100, block_pct / 100)
                    for amt, p in zip(results_df["amount_inr"], probs)
                ]
                results_df["risk_tier"] = [a[0] for a in actions]
                results_df["recommended_action"] = [a[1] for a in actions]

                # Top KPI Strip
                total_vol = results_df["amount_inr"].sum()
                flagged_df = results_df[results_df["recommended_action"] != "APPROVE"]
                flagged_vol = flagged_df["amount_inr"].sum()

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Transactions Screened", f"{len(results_df):,}")
                m2.metric("Total Statement Value", format_inr(total_vol).replace(".00", ""))
                m3.metric("Flagged (OTP + Block)", f"{len(flagged_df):,}")
                m4.metric("Value at Risk", format_inr(flagged_vol).replace(".00", ""))

                # Batch Visual Analytics Row
                st.write("")
                v1, v2 = st.columns(2, gap="large")

                with v1:
                    st.markdown('<div class="section-kicker">Decision Breakdown</div>', unsafe_allow_html=True)
                    counts = results_df["recommended_action"].value_counts()
                    order = ["APPROVE", "STEP-UP AUTH (OTP)", "BLOCK & ALERT"]
                    vals = [int(counts.get(k, 0)) for k in order]
                    colors = ["#10B981", "#F59E0B", "#F43F5E"]

                    fig1, ax1 = plt.subplots(figsize=(5.5, 2.8))
                    fig1.patch.set_facecolor("#111827")
                    ax1.set_facecolor("#111827")
                    bars = ax1.barh(order, vals, color=colors, height=0.52)
                    for b in bars:
                        w = b.get_width()
                        ax1.text(w + max(vals) * 0.02, b.get_y() + b.get_height() / 2, f"{int(w)}", va="center", color="#F8FAFC", fontweight="bold", fontsize=9)
                    ax1.set_xlim(0, max(vals) * 1.18 if max(vals) > 0 else 1)
                    ax1.tick_params(colors="#CBD5E1", labelsize=8.5)
                    ax1.grid(axis="x", linestyle="--", alpha=0.14, color="#94A3B8")
                    for s in ["top", "right"]:
                        ax1.spines[s].set_visible(False)
                    for s in ["bottom", "left"]:
                        ax1.spines[s].set_color("#334155")
                    plt.tight_layout()
                    st.pyplot(fig1, width="stretch")
                    plt.close(fig1)

                with v2:
                    st.markdown('<div class="section-kicker">Average Risk % by Payment Channel</div>', unsafe_allow_html=True)
                    ch_risk = results_df.groupby("channel")["fraud_probability_pct"].mean().sort_values(ascending=True)

                    fig2, ax2 = plt.subplots(figsize=(5.5, 2.8))
                    fig2.patch.set_facecolor("#111827")
                    ax2.set_facecolor("#111827")
                    bars2 = ax2.barh(ch_risk.index, ch_risk.values, color="#6366F1", height=0.52)
                    for b in bars2:
                        w = b.get_width()
                        ax2.text(w + 0.6, b.get_y() + b.get_height() / 2, f"{w:.1f}%", va="center", color="#F8FAFC", fontweight="bold", fontsize=9)
                    ax2.set_xlim(0, max(ch_risk.values) * 1.25 if len(ch_risk) and max(ch_risk.values) > 0 else 10)
                    ax2.tick_params(colors="#CBD5E1", labelsize=8.5)
                    ax2.grid(axis="x", linestyle="--", alpha=0.14, color="#94A3B8")
                    for s in ["top", "right"]:
                        ax2.spines[s].set_visible(False)
                    for s in ["bottom", "left"]:
                        ax2.spines[s].set_color("#334155")
                    plt.tight_layout()
                    st.pyplot(fig2, width="stretch")
                    plt.close(fig2)

                # Interactive Filter & Table
                st.markdown("---")
                f1, f2 = st.columns([2, 1])
                with f1:
                    action_filter = st.multiselect(
                        "Filter by Decision",
                        options=["BLOCK & ALERT", "STEP-UP AUTH (OTP)", "APPROVE"],
                        default=["BLOCK & ALERT", "STEP-UP AUTH (OTP)", "APPROVE"],
                    )
                with f2:
                    above_limit_only = st.checkbox(f"Show only > {format_inr(min_alert_inr).replace('.00', '')}")

                filtered_df = results_df[results_df["recommended_action"].isin(action_filter)]
                if above_limit_only:
                    filtered_df = filtered_df[filtered_df["amount_inr"] > min_alert_inr]

                st.dataframe(
                    filtered_df,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "amount_inr": st.column_config.NumberColumn("Amount (₹)", format="₹%.2f"),
                        "account_age_years": st.column_config.NumberColumn("Account Age", format="%.1f yrs"),
                        "fraud_probability_pct": st.column_config.ProgressColumn(
                            "Fraud Risk %",
                            format="%.2f%%",
                            min_value=0,
                            max_value=100,
                        ),
                    },
                )

                csv_output = results_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Export Complete Audit Report (CSV)",
                    data=csv_output,
                    file_name="finguard_audit_report_inr.csv",
                    mime="text/csv",
                    type="primary",
                    width="stretch",
                )
        except Exception as e:
            st.error(f"Could not process file: {e}")
    else:
        st.info("Upload your `indian_bank_statement.csv` (or download the sample template above) to run a full batch fraud audit.")


# ==========================================
# PAGE 3: MODEL INTELLIGENCE
# ==========================================
elif page == "Model Intelligence":
    render_page_banner(
        "Model Intelligence & Explainability",
        "Inspect Random Forest feature weights, training dataset distribution, and test-set confusion matrix.",
        min_alert_inr,
    )

    clf = pipeline.named_steps["classifier"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Algorithm", "Random Forest")
    k2.metric("Decision Trees", f"{clf.n_estimators}")
    k3.metric("Max Tree Depth", f"{clf.max_depth}")
    k4.metric("Imbalance Handler", "SMOTE")

    st.write("")
    c_feat, c_cm = st.columns([1.2, 1.0], gap="large")

    with c_feat:
        st.markdown('<div class="section-kicker">Top Fraud Prediction Drivers</div>', unsafe_allow_html=True)
        imp_df = get_feature_importance_df(pipeline)

        fig, ax = plt.subplots(figsize=(6.8, 4.0))
        fig.patch.set_facecolor("#111827")
        ax.set_facecolor("#111827")

        palette = ["#334155", "#475569", "#4F46E5", "#6366F1", "#3B82F6", "#0EA5E9", "#14B8A6", "#10B981"]
        bars = ax.barh(imp_df["Feature"], imp_df["Importance"] * 100, color=palette[:len(imp_df)], height=0.58)
        for bar in bars:
            w = bar.get_width()
            ax.text(w + 0.4, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", color="#F8FAFC", fontsize=9, fontweight="bold")

        ax.set_xlabel("Relative Importance (%)", color="#94A3B8", fontsize=9.5)
        ax.tick_params(colors="#E2E8F0", labelsize=9)
        ax.set_xlim(0, max(imp_df["Importance"] * 100) * 1.2)
        ax.grid(axis="x", linestyle="--", alpha=0.14, color="#94A3B8")
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        for s in ["bottom", "left"]:
            ax.spines[s].set_color("#334155")

        plt.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with c_cm:
        st.markdown('<div class="section-kicker">Test-Set Confusion Matrix</div>', unsafe_allow_html=True)
        if os.path.exists("confusion_matrix.png"):
            st.image("confusion_matrix.png", width="stretch")
        else:
            st.warning("Run `python train_model.py` to generate `confusion_matrix.png`.")

    if os.path.exists("banking_transactions.csv"):
        st.markdown("---")
        st.markdown('<div class="section-kicker">Training Dataset Snapshot</div>', unsafe_allow_html=True)
        raw_df = pd.read_csv("banking_transactions.csv")
        d1, d2, d3 = st.columns(3)
        d1.metric("Training Records", f"{len(raw_df):,}")
        d2.metric("Fraud Rate", f"{raw_df['is_fraud'].mean() * 100:.2f}%")
        d3.metric("Median Amount", format_inr(raw_df["amount_inr"].median()))
        st.dataframe(raw_df.head(10), width="stretch", hide_index=True)
        