import streamlit as st
import plotly.graph_objects as go
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

st.set_page_config(page_title='CYCLONE GUARD v3.3', page_icon='📡', layout='wide')
st.title('📡 CYCLONE GUARD v3.3 — Supervisory Post-Processing Workstation (+24h)')

class SpatiotemporalGraphTransformer(nn.Module):
    def __init__(self, node_dim=5, d_model=32, nhead=4, num_layers=2):
        super().__init__()
        self.spatial_graph_proj = nn.Sequential(nn.Linear(node_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.temporal_pos_emb = nn.Parameter(torch.randn(1, 4, d_model) * 0.05)
        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=64, dropout=0.1, activation='gelu', batch_first=True)
        self.transformer = nn.TransformerEncoder(enc, num_layers=num_layers)
        self.head = nn.Sequential(nn.Linear(d_model, 16), nn.GELU(), nn.Linear(16, 2))
    def forward(self, x):
        return self.head(self.transformer(self.spatial_graph_proj(x) + self.temporal_pos_emb)[:, -1, :])

@st.cache_resource
def load_all():
    ck = torch.load('cyclone_guard_transformer_v3.pt', map_location='cpu', weights_only=False)
    m = SpatiotemporalGraphTransformer()
    m.load_state_dict(ck['model_state_dict'])
    return m, ck['scaler_mean'], ck['scaler_scale'], ck['q_90'], ck['abstain_threshold_km'], pd.read_csv('real_atcf_verified_benchmark.csv')

model, s_mean, s_scale, q_90, abstain_thr, df_real = load_all()

st.sidebar.header('4-STEP HISTORY (t-18h to t=0)')
sid = st.sidebar.text_input('Storm ID', 'EP2026-ALPHA')
la18, lo18 = st.sidebar.number_input('Lat -18h', value=15.10), st.sidebar.number_input('Lon -18h', value=-101.00)
la12, lo12 = st.sidebar.number_input('Lat -12h', value=15.55), st.sidebar.number_input('Lon -12h', value=-102.15)
la6, lo6 = st.sidebar.number_input('Lat -6h', value=16.05), st.sidebar.number_input('Lon -6h', value=-103.35)
la0, lo0 = st.sidebar.number_input('Lat 0h', value=16.50), st.sidebar.number_input('Lon 0h', value=-104.50)
v, p = st.sidebar.number_input('Wind [m/s]', value=54.0), st.sidebar.number_input('MSLP [hPa]', value=958.0)
d, k = st.sidebar.number_input('Dist [km]', value=615.0), st.sidebar.number_input('K_rep', value=1.08)

seq = np.array([[[la18-la0, lo18-lo0, v, p, k*0.7],
                 [la12-la0, lo12-lo0, v, p, k*0.85],
                 [la6-la0, lo6-lo0, v, p, k*0.95],
                 [0.0, 0.0, v, p, k*np.exp(-d/1000.0)]]], dtype=np.float32)

model.train()
with torch.no_grad():
    mc = np.stack([model(torch.tensor(((seq - s_mean) / s_scale).astype(np.float32))).numpy()[0] for _ in range(30)])

dla, dlo = float(mc[:, 0].mean()), float(mc[:, 1].mean())
pred_lat, pred_lon = la0 + dla, lo0 + dlo
cone = round(float(np.sqrt(mc[:, 0].var() + mc[:, 1].var()) * 111.0) * q_90, 1)
abstain = cone > abstain_thr

c1, c2, c3, c4 = st.columns(4)
c1.metric('Storm ID', sid)
c2.metric('Fix +24h', f'{pred_lat:.2f}, {pred_lon:.2f}')
c3.metric('90% Conformal Cone', f'{cone} km')
if abstain:
    c4.error('GATE: ABSTAIN (High Uncertainty)')
else:
    c4.success('GATE: TRUST GUIDANCE')

tab1, tab2 = st.tabs(['Live Trajectory & Conformal Cone', 'NOAA ATCF Historical Benchmark (2020-2023)'])

with tab1:
    df_live = pd.DataFrame([
        {'Step': 't - 18h (Observed)', 'Lat [deg]': round(la18, 2), 'Lon [deg]': round(lo18, 2), 'Wind [m/s]': v, 'MSLP [hPa]': p, 'Status': 'Historical Fix'},
        {'Step': 't - 12h (Observed)', 'Lat [deg]': round(la12, 2), 'Lon [deg]': round(lo12, 2), 'Wind [m/s]': v, 'MSLP [hPa]': p, 'Status': 'Historical Fix'},
        {'Step': 't - 6h (Observed)',  'Lat [deg]': round(la6, 2),  'Lon [deg]': round(lo6, 2),  'Wind [m/s]': v, 'MSLP [hPa]': p, 'Status': 'Historical Fix'},
        {'Step': 't = 0h (Current)',   'Lat [deg]': round(la0, 2),  'Lon [deg]': round(lo0, 2),  'Wind [m/s]': v, 'MSLP [hPa]': p, 'Status': 'Analysis Fix'},
        {'Step': 't + 24h (Forecast)', 'Lat [deg]': round(pred_lat, 2), 'Lon [deg]': round(pred_lon, 2), 'Wind [m/s]': v, 'MSLP [hPa]': p, 'Status': f'90% Cone: {cone} km ({"ABSTAIN" if abstain else "TRUST"})'}
    ])
    st.dataframe(df_live, use_container_width=True)

    angles = np.linspace(0, 2 * np.pi, 60)
    r_deg_lat = cone / 111.0
    r_deg_lon = cone / (111.0 * max(0.2, np.cos(np.radians(pred_lat))))
    cone_lats = pred_lat + r_deg_lat * np.sin(angles)
    cone_lons = pred_lon + r_deg_lon * np.cos(angles)

    fig = go.Figure()
    fig.add_trace(go.Scattergeo(
        lat=cone_lats, lon=cone_lons, mode='lines', fill='toself',
        fillcolor='rgba(217, 83, 79, 0.20)', line=dict(color='#d9534f', dash='dot'),
        name=f'90% Conformal Cone ({cone} km)'
    ))
    fig.add_trace(go.Scattergeo(
        lat=[la18, la12, la6, la0, pred_lat], lon=[lo18, lo12, lo6, lo0, pred_lon],
        mode='lines+markers+text', line=dict(color='#d9534f', width=3),
        text=['-18h', '-12h', '-6h', 'T+0', '+24h'], textposition='top right',
        name=f'{sid} Trajectory'
    ))
    fig.update_geos(
        projection_type='mercator', showland=True, landcolor='#eaeaea',
        showocean=True, oceancolor='#d4e6f1', showcountries=True,
        lataxis_range=[min(la18, pred_lat) - 8, max(la18, pred_lat) + 8],
        lonaxis_range=[min(lo18, pred_lon) - 10, max(lo18, pred_lon) + 10]
    )
    fig.update_layout(height=460, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.dataframe(df_real, use_container_width=True)
