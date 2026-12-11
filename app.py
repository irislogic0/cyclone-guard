import pickle
import streamlit as st
import plotly.graph_objects as go
import numpy as np
import pandas as pd

st.set_page_config(page_title='CYCLONE GUARD v3.4', page_icon='📡', layout='wide')
st.title('📡 CYCLONE GUARD v3.4 — Multi-Model NWP Residual & Conformal Workstation (+24h)')

@st.cache_resource
def load_v4():
    with open('cyclone_guard_v3_4.pkl', 'rb') as f:
        art = pickle.load(f)
    df26 = pd.read_csv('season_2026_verified_benchmark.csv')
    return art, df26

art, df_2026 = load_v4()
rlat, rlon, q_90, abstain_thr = art['reg_lat'], art['reg_lon'], art['q_90'], art['abstain_threshold_km']

st.sidebar.header('MULTI-MODEL NWP INPUTS (+24h)')
sid = st.sidebar.text_input('System ID', 'EP2026-ALPHA')
lat0 = st.sidebar.number_input('Current Lat (t=0)', value=16.50)
lon0 = st.sidebar.number_input('Current Lon (t=0)', value=-104.50)
v_ms = st.sidebar.number_input('Max Wind [m/s]', value=54.0)
dlat6 = st.sidebar.number_input('6h Motion dLat [deg]', value=0.45)
dlon6 = st.sidebar.number_input('6h Motion dLon [deg]', value=-1.15)
ens_lat = st.sidebar.number_input('NWP Consensus Lat (+24h)', value=18.20)
ens_lon = st.sidebar.number_input('NWP Consensus Lon (+24h)', value=-107.80)
spread_km = st.sidebar.number_input('NWP Model Spread [km]', value=68.0)
n_models = st.sidebar.slider('Active NWP Models', 2, 5, 4)

X_in = pd.DataFrame([{
    'ens_spread_km': spread_km, 'n_models': n_models,
    'lat': lat0, 'lon': lon0, 'V_ms': v_ms,
    'dLat_6h': dlat6, 'dLon_6h': dlon6
}])

pred_lat = float(ens_lat + rlat.predict(X_in)[0])
pred_lon = float(ens_lon + rlon.predict(X_in)[0])
cone_90 = round(float(max(30.0, 25.0 + 0.85 * spread_km) * q_90), 1)
abstain = cone_90 > abstain_thr

c1, c2, c3, c4 = st.columns(4)
c1.metric('System ID', sid)
c2.metric('Corrected +24h Fix', f'{pred_lat:.2f}, {pred_lon:.2f}')
c3.metric('90% Conformal Cone', f'{cone_90} km')
if abstain:
    c4.error('GATE: ABSTAIN (High NWP Spread)')
else:
    c4.success('GATE: TRUST GUIDANCE')

tab1, tab2 = st.tabs(['Live Corrected Trajectory & Cone', 'Season 2026 Blind Audit (N=149)'])

with tab1:
    angles = np.linspace(0, 2 * np.pi, 60)
    r_lat = cone_90 / 111.0
    r_lon = cone_90 / (111.0 * max(0.2, np.cos(np.radians(pred_lat))))
    margin_lat = max(5.0, r_lat + 2.0)
    margin_lon = max(6.0, r_lon + 2.5)

    fig = go.Figure()
    fig.add_trace(go.Scattergeo(
        lat=pred_lat + r_lat * np.sin(angles),
        lon=pred_lon + r_lon * np.cos(angles),
        mode='lines', fill='toself', fillcolor='rgba(46, 134, 193, 0.22)',
        line=dict(color='#2e86c1', dash='dot'), name=f'90% Conformal Cone ({cone_90} km)'
    ))
    fig.add_trace(go.Scattergeo(
        lat=[lat0, ens_lat], lon=[lon0, ens_lon],
        mode='lines+markers', line=dict(color='gray', dash='dash', width=2),
        name='Raw NWP Consensus (+24h)'
    ))
    fig.add_trace(go.Scattergeo(
        lat=[lat0, pred_lat], lon=[lon0, pred_lon],
        mode='lines+markers+text', line=dict(color='#d9534f', width=3),
        text=['T+0', '+24h (Corrected)'], textposition='top right',
        name=f'{sid} Corrected Track'
    ))
    fig.update_geos(
        projection_type='mercator', showland=True, landcolor='#eaeaea',
        showocean=True, oceancolor='#d4e6f1', showcountries=True,
        lataxis_range=[min(lat0, pred_lat) - margin_lat, max(lat0, pred_lat) + margin_lat],
        lonaxis_range=[min(lon0, pred_lon) - margin_lon, max(lon0, pred_lon) + margin_lon]
    )
    fig.update_layout(height=480, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, width='stretch')

with tab2:
    st.dataframe(df_2026, width='stretch')
