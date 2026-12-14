
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Demand Intelligence | Sales Forecasting",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

# --------------------------------------------------
# CUSTOM DESIGN
# --------------------------------------------------

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background: #0B1120;
        color: #E5E7EB;
    }

    [data-testid="stSidebar"] {
        background: #111827;
        border-right: 1px solid #263247;
    }

    [data-testid="stSidebar"] * {
        color: #CBD5E1;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1500px;
    }

    h1, h2, h3 {
        font-family: 'Space Grotesk', sans-serif !important;
        color: #F8FAFC !important;
    }

    .main-header {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 30px;
        font-weight: 700;
        color: #F8FAFC;
        letter-spacing: -1px;
    }

    .sub-header {
        color: #94A3B8;
        font-size: 13px;
        margin-top: 5px;
    }

    .section-title {
        font-family: 'Space Grotesk', sans-serif;
        color: #F1F5F9;
        font-size: 19px;
        font-weight: 600;
        margin-top: 15px;
        margin-bottom: 4px;
    }

    .section-subtitle {
        color: #64748B;
        font-size: 12px;
        margin-bottom: 16px;
    }

    div[data-testid="stMetric"] {
        background: #151F31;
        border: 1px solid #27364D;
        padding: 19px;
        border-radius: 12px;
    }

    div[data-testid="stMetricLabel"] {
        color: #94A3B8;
        font-size: 12px;
    }

    div[data-testid="stMetricValue"] {
        color: #F8FAFC;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 26px;
    }

    div[data-testid="stMetricDelta"] {
        font-size: 11px;
    }

    div[data-testid="stPlotlyChart"] {
        background: #111B2B;
        border: 1px solid #263247;
        border-radius: 12px;
        padding: 10px;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid #263247;
        border-radius: 10px;
    }

    .status {
        display: inline-block;
        padding: 6px 12px;
        background: #12352F;
        color: #4ADE80;
        border-radius: 20px;
        font-size: 11px;
        font-weight: 600;
    }

    .footer {
        color: #64748B;
        font-size: 11px;
        border-top: 1px solid #263247;
        padding-top: 18px;
        margin-top: 35px;
    }

    .stTabs [data-baseweb="tab"] {
        color: #94A3B8;
    }

    .stTabs [aria-selected="true"] {
        color: #38BDF8 !important;
    }

    button[kind="primary"] {
        background: #0284C7;
        border: none;
    }
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data(show_spinner="Loading sales and forecast data...")
def load_data():

    train = pd.read_csv(
        RAW_DIR / "train.csv",
        parse_dates=["date"]
    )

    test = pd.read_csv(
        RAW_DIR / "test.csv",
        parse_dates=["date"]
    )

    forecast = pd.read_csv(
        PROCESSED_DIR / "final_sales_forecast.csv"
    )

    stores = pd.read_csv(RAW_DIR / "stores.csv")

    # Connect forecast predictions with their test records
    forecast_data = test.merge(
        forecast,
        on="id",
        how="inner",
        validate="one_to_one"
    )

    # Add store information
    forecast_data = forecast_data.merge(
        stores,
        on="store_nbr",
        how="left"
    )

    return train, forecast_data, stores

try:
    train, forecast_data, stores = load_data()

except Exception as e:
    st.error(f"Unable to load project data: {e}")
    st.stop()

# --------------------------------------------------
# SIDEBAR FILTERS
# --------------------------------------------------

st.sidebar.markdown("## DEMAND / INTELLIGENCE")
st.sidebar.caption("SALES ANALYTICS PLATFORM")

st.sidebar.divider()

st.sidebar.markdown("### Forecast Filters")

families = ["All"] + sorted(forecast_data["family"].unique().tolist())
selected_family = st.sidebar.selectbox(
    "Product Family",
    families
)

store_options = ["All"] + sorted(
    forecast_data["store_nbr"].unique().tolist()
)

selected_store = st.sidebar.selectbox(
    "Store Number",
    store_options
)

st.sidebar.divider()

st.sidebar.markdown("### Platform Information")
st.sidebar.caption("Model: LightGBM Regressor")
st.sidebar.caption("Forecast horizon: 16 days")
st.sidebar.caption("Forecast period: 16–31 August 2017")
st.sidebar.caption("Validation RMSLE: 0.41666")

st.sidebar.divider()
st.sidebar.caption("Sales Forecasting System | 2026")

# --------------------------------------------------
# APPLY FILTERS
# --------------------------------------------------

filtered_forecast = forecast_data.copy()

if selected_family != "All":
    filtered_forecast = filtered_forecast[
        filtered_forecast["family"] == selected_family
    ]

if selected_store != "All":
    filtered_forecast = filtered_forecast[
        filtered_forecast["store_nbr"] == selected_store
    ]

# --------------------------------------------------
# HEADER
# --------------------------------------------------

header_left, header_right = st.columns([4, 1])

with header_left:
    st.markdown(
        '<div class="main-header">Sales & Demand Intelligence</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="sub-header">'
        'Historical performance analysis and predictive demand forecasting'
        '</div>',
        unsafe_allow_html=True
    )

with header_right:
    st.markdown(
        '<div style="text-align:right;padding-top:10px;">'
        '<span class="status">● MODEL ACTIVE</span>'
        '</div>',
        unsafe_allow_html=True
    )

st.divider()

# --------------------------------------------------
# EXECUTIVE OVERVIEW
# --------------------------------------------------

st.markdown(
    '<div class="section-title">Executive Overview</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-subtitle">'
    'Forecast performance based on the selected filters'
    '</div>',
    unsafe_allow_html=True
)

total_forecast = filtered_forecast["sales"].sum()
average_forecast = filtered_forecast["sales"].mean()
total_records = len(filtered_forecast)
unique_stores = filtered_forecast["store_nbr"].nunique()

m1, m2, m3, m4 = st.columns(4)

m1.metric(
    "Forecasted Sales",
    f"{total_forecast:,.0f}"
)

m2.metric(
    "Average Predicted Sales",
    f"{average_forecast:,.2f}"
)

m3.metric(
    "Forecast Records",
    f"{total_records:,}"
)

m4.metric(
    "Stores Covered",
    f"{unique_stores:,}"
)

st.write("")

# --------------------------------------------------
# TABS
# --------------------------------------------------

tab1, tab2, tab3 = st.tabs([
    "Overview",
    "Forecast Analysis",
    "Data Explorer"
])

# ==================================================
# TAB 1: OVERVIEW
# ==================================================

with tab1:

    left, right = st.columns([1.65, 1])

    # Historical sales trend
    with left:

        st.markdown(
            '<div class="section-title">Historical Sales Trend</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-subtitle">'
            'Daily total sales across the historical dataset'
            '</div>',
            unsafe_allow_html=True
        )

        historical_daily = (
            train.groupby("date", as_index=False)["sales"]
            .sum()
            .sort_values("date")
        )

        fig_history = px.line(
            historical_daily,
            x="date",
            y="sales"
        )

        fig_history.update_traces(
            line=dict(color="#38BDF8", width=2),
            hovertemplate="Date: %{x|%d %b %Y}<br>Sales: %{y:,.0f}<extra></extra>"
        )

        fig_history.update_layout(
            template="plotly_dark",
            height=340,
            margin=dict(l=15, r=15, t=20, b=15),
            paper_bgcolor="#111B2B",
            plot_bgcolor="#111B2B",
            xaxis_title="Date",
            yaxis_title="Total Sales",
            showlegend=False
        )

        fig_history.update_xaxes(showgrid=False)
        fig_history.update_yaxes(gridcolor="#263247")

        st.plotly_chart(fig_history, use_container_width=True)

    # Product family performance
    with right:

        st.markdown(
            '<div class="section-title">Product Mix</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-subtitle">'
            'Forecasted sales contribution by family'
            '</div>',
            unsafe_allow_html=True
        )

        family_sales = (
            filtered_forecast.groupby("family", as_index=False)["sales"]
            .sum()
            .sort_values("sales", ascending=False)
        )

        fig_family = px.bar(
            family_sales.head(10).sort_values("sales"),
            x="sales",
            y="family",
            orientation="h"
        )

        fig_family.update_traces(
            marker_color="#38BDF8",
            hovertemplate="%{y}<br>Sales: %{x:,.0f}<extra></extra>"
        )

        fig_family.update_layout(
            template="plotly_dark",
            height=340,
            margin=dict(l=10, r=15, t=20, b=15),
            paper_bgcolor="#111B2B",
            plot_bgcolor="#111B2B",
            xaxis_title="Forecasted Sales",
            yaxis_title="",
            showlegend=False
        )

        fig_family.update_xaxes(showgrid=True, gridcolor="#263247")
        fig_family.update_yaxes(showgrid=False)

        st.plotly_chart(fig_family, use_container_width=True)

    # Store ranking
    st.markdown(
        '<div class="section-title">Store Performance</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">'
        'Top stores by predicted sales'
        '</div>',
        unsafe_allow_html=True
    )

    store_sales = (
        filtered_forecast.groupby("store_nbr", as_index=False)["sales"]
        .sum()
        .sort_values("sales", ascending=False)
        .head(10)
    )

    fig_store = px.bar(
        store_sales,
        x="store_nbr",
        y="sales"
    )

    fig_store.update_traces(
        marker_color="#818CF8",
        hovertemplate="Store %{x}<br>Sales: %{y:,.0f}<extra></extra>"
    )

    fig_store.update_layout(
        template="plotly_dark",
        height=320,
        margin=dict(l=15, r=15, t=20, b=15),
        paper_bgcolor="#111B2B",
        plot_bgcolor="#111B2B",
        xaxis_title="Store Number",
        yaxis_title="Forecasted Sales",
        showlegend=False
    )

    fig_store.update_xaxes(showgrid=False)
    fig_store.update_yaxes(gridcolor="#263247")

    st.plotly_chart(fig_store, use_container_width=True)

# ==================================================
# TAB 2: FORECAST ANALYSIS
# ==================================================

with tab2:

    st.markdown(
        '<div class="section-title">Demand Forecast Analysis</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">'
        'Daily recursive predictions for 16–31 August 2017'
        '</div>',
        unsafe_allow_html=True
    )

    daily_forecast = (
        filtered_forecast.groupby("date", as_index=False)["sales"]
        .sum()
        .sort_values("date")
    )

    fig_forecast = go.Figure()

    fig_forecast.add_trace(
        go.Scatter(
            x=daily_forecast["date"],
            y=daily_forecast["sales"],
            mode="lines+markers",
            name="Predicted Sales",
            line=dict(color="#38BDF8", width=3),
            marker=dict(size=7),
            fill="tozeroy",
            fillcolor="rgba(56,189,248,0.08)"
        )
    )

    fig_forecast.update_layout(
        template="plotly_dark",
        height=430,
        paper_bgcolor="#111B2B",
        plot_bgcolor="#111B2B",
        margin=dict(l=20, r=20, t=30, b=20),
        xaxis_title="Forecast Date",
        yaxis_title="Predicted Sales",
        hovermode="x unified"
    )

    fig_forecast.update_xaxes(showgrid=False)
    fig_forecast.update_yaxes(gridcolor="#263247")

    st.plotly_chart(fig_forecast, use_container_width=True)

    # Daily forecast table
    st.markdown("### Daily Forecast Summary")

    daily_display = daily_forecast.copy()
    daily_display["date"] = daily_display["date"].dt.strftime("%d %b %Y")
    daily_display["sales"] = daily_display["sales"].round(2)

    st.dataframe(
        daily_display.rename(
            columns={
                "date": "Forecast Date",
                "sales": "Predicted Sales"
            }
        ),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        label="Download Forecast CSV",
        data=filtered_forecast[
            ["id", "date", "store_nbr", "family", "sales"]
        ].to_csv(index=False).encode("utf-8"),
        file_name="filtered_sales_forecast.csv",
        mime="text/csv"
    )

# ==================================================
# TAB 3: DATA EXPLORER
# ==================================================

with tab3:

    st.markdown(
        '<div class="section-title">Forecast Data Explorer</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">'
        'Explore individual store and product-family predictions'
        '</div>',
        unsafe_allow_html=True
    )

    search_text = st.text_input(
        "Search product family",
        placeholder="Enter a product family..."
    )

    explorer_data = filtered_forecast.copy()

    if search_text:
        explorer_data = explorer_data[
            explorer_data["family"].str.contains(
                search_text,
                case=False,
                na=False
            )
        ]

    explorer_data = explorer_data.sort_values(
        "sales",
        ascending=False
    )

    st.dataframe(
        explorer_data[
            ["id", "date", "store_nbr", "family", "sales"]
        ].rename(
            columns={
                "id": "ID",
                "date": "Date",
                "store_nbr": "Store",
                "family": "Product Family",
                "sales": "Predicted Sales"
            }
        ),
        use_container_width=True,
        hide_index=True,
        height=500
    )

    st.download_button(
        label="Export Explorer Data",
        data=explorer_data.to_csv(index=False).encode("utf-8"),
        file_name="sales_forecast_data.csv",
        mime="text/csv"
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("""
<div class="footer">
    SALES & DEMAND INTELLIGENCE &nbsp; | &nbsp;
    POWERED BY LIGHTGBM &nbsp; | &nbsp;
    HISTORICAL DATA + RECURSIVE FORECASTING
</div>
""", unsafe_allow_html=True)