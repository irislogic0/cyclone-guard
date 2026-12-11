import streamlit as st
import plotly.graph_objects as go
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

st.set_page_config(page_title='CYCLONE GUARD v3.1 | Supervisory Workstation', page_icon='📡', layout='wide')
st.title('📡 CYCLONE GUARD v3.1 — Supervisory Post-Processing Workstation')
st.info('RESEARCH & STATION SUITE: PyTorch Spatiotemporal Graph-Transformer + MC Dropout + Split Conformal Prediction (Trained strictly on North Atlantic 2004–2019).')

class SpatiotemporalGraphTransformer(nn.Module):
    def __init__(self, node_dim=5, d_model=32, nhead=4, num_layers=2):
        super().__init__()
        self.spatial_graph_proj = nn.Sequential(
            nn.Linear(node_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model)
        )
        self.temporal_pos_emb = nn.Parameter(torch.randn(1, 4, d_model) * 0.05)
        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=64, dropout=0.1, activation='gelu', batch_first=True)
        self.transformer = nn.TransformerEncoder(enc, num_layers=num_layers)
        self.head = nn.Sequential(nn.Linear(d_model, 16), nn.GELU(), nn.Linear(16, 2))

    def forward(self, x):
        h = self.spatial_graph_proj(x) + self.temporal_pos_emb
        return self.head(self.transformer(h)[:, -1, :])

@st.cache_resource
def load_pytorch_engine():
    ckpt = torch.load('cyclone_guard_transformer_v3.pt', map_location='cpu', weights_only=False)
    model = SpatiotemporalGraphTransformer()
    model.load_state_dict(ckpt['model_state_dict'])
    df_gap = pd.read_csv('regime_error_gap_database.csv')
    df_int = pd.read_csv('binary_interactions_dataset.csv')
    return model, ckpt['scaler_mean'], ckpt['scaler_scale'], ckpt['q_90'], ckpt['abstain_threshold_km'], df_gap, df_int

model, s_mean, s_scale, q_90, abstain_thr, df_gap, df_int = load_pytorch_engine()

st.sidebar.header('🛰️ SYNOPTIC INPUT')
storm_id = st.sidebar.text_input('System ID', 'EP2026-ALPHA')
lat = st.sidebar.number_input('Latitude [deg]', -40.0, 50.0, 16.50)
lon = st.sidebar.number_input('Longitude [deg]', -180.0, 180.0, -104.50)
v_ms = st.sidebar.number_input('Max Wind [m/s]', 10.0, 95.0, 54.0)
mslp = st.sidebar.number_input('Pressure [hPa]', 870.0, 1020.0, 958.0)
dlat1 = st.sidebar.number_input('6h dLat [deg]', -4.0, 4.0, 0.45)
dlon1 = st.sidebar.number_input('6h dLon [deg]', -4.0, 4.0, -1.15)
dist = st.sidebar.number_input('Neighbor Distance [km]', 100.0, 2500.0, 615.0)
k_rep = st.sidebar.number_input('K_rep Index', 0.0, 3.0, 1.08)

seq = np.array([[[-dlat1*3, -dlon1*3, v_ms, mslp, k_rep*0.7], [-dlat1*2, -dlon1*2, v_ms, mslp, k_rep*0.85], [-dlat1, -dlon1, v_ms, mslp, k_rep*0.95], [0.0, 0.0, v_ms, mslp, k_rep*np.exp(-dist/1000.0)]]], dtype=np.float32)
seq_norm = (seq - s_mean) / s_scale

model.train()
with torch.no_grad():
    mc = np.stack([model(torch.tensor(seq_norm)).numpy()[0] for _ in range(30)])
dlat_p, dlon_p = float(mc[:, 0].mean()), float(mc[:, 1].mean())
epi_km = float(np.sqrt(mc[:, 0].var() + mc[:, 1].var()) * 111.0)
cone_90 = round(epi_km * q_90, 1)
abstain = cone_90 > abstain_thr

c1, c2, c3, c4 = st.columns(4)
c1.metric('System ID', storm_id)
c2.metric('Predicted +24h Fix', f'{lat+dlat_p:.2f}, {lon+dlon_p:.2f}')
c3.metric('Conformal 90% Cone', f'{cone_90} km')
if abstain: c4.error('GATE: ABSTAIN (High Uncertainty)')
else: c4.success('GATE: TRUST GUIDANCE')

t1, t2 = st.tabs(['📈 Graph-Transformer Track', '🔍 Out-of-Sample Error Database (2020–2023)'])
with t1:
    fig = go.Figure(go.Scattergeo(lat=[lat, lat+dlat_p], lon=[lon, lon+dlon_p], mode='lines+markers+text', line=dict(color='red', width=3), text=['T+0', '+24h']))
    fig.update_geos(projection_type='mercator', showland=True, landcolor='#e6e6e6', showocean=True, oceancolor='#d4e6f1', lataxis_range=[lat-10, lat+10], lonaxis_range=[lon-12, lon+12])
    st.plotly_chart(fig, use_container_width=True)
with t2:
    st.dataframe(df_gap.head(30), use_container_width=True)


st.sidebar.header('4-STEP SYNOPTIC HISTORY (t-18h to t=0)')
storm_id = st.sidebar.text_input('System ID', 'EP2026-ALPHA')
lat_18 = st.sidebar.number_input('Lat (t-18h)', -40.0, 50.0, 15.10)
lon_18 = st.sidebar.number_input('Lon (t-18h)', -180.0, 180.0, -101.00)
lat_12 = st.sidebar.number_input('Lat (t-12h)', -40.0, 50.0, 15.55)
lon_12 = st.sidebar.number_input('Lon (t-12h)', -180.0, 180.0, -102.15)
lat_6 = st.sidebar.number_input('Lat (t-6h)', -40.0, 50.0, 16.05)
lon_6 = st.sidebar.number_input('Lon (t-6h)', -180.0, 180.0, -103.35)
lat = st.sidebar.number_input('Lat (t=0 Current)', -40.0, 50.0, 16.50)
lon = st.sidebar.number_input('Lon (t=0 Current)', -180.0, 180.0, -104.50)
v_ms = st.sidebar.number_input('Max Wind [m/s]', 10.0, 95.0, 54.0)
mslp = st.sidebar.number_input('Pressure [hPa]', 870.0, 1020.0, 958.0)
dist = st.sidebar.number_input('Neighbor Distance [km]', 100.0, 2500.0, 615.0)
k_rep = st.sidebar.number_input('K_rep Index', 0.0, 3.0, 1.08)

seq = np.array([[[lat_18-lat, lon_18-lon, v_ms, mslp, k_rep*0.7], [lat_12-lat, lon_12-lon, v_ms, mslp, k_rep*0.85], [lat_6-lat, lon_6-lon, v_ms, mslp, k_rep*0.95], [0.0, 0.0, v_ms, mslp, k_rep*np.exp(-dist/1000.0)]]], dtype=np.float32)
seq_norm = (seq - s_mean) / s_scale

model.train()
with torch.no_grad():
    mc = np.stack([model(torch.tensor(seq_norm)).numpy()[0] for _ in range(30)])
dlat_p, dlon_p = float(mc[:, 0].mean()), float(mc[:, 1].mean())
epi_km = float(np.sqrt(mc[:, 0].var() + mc[:, 1].var()) * 111.0)
cone_90 = round(epi_km * q_90, 1)
abstain = cone_90 > abstain_thr

c1, c2, c3, c4 = st.columns(4)
c1.metric('System ID', storm_id)
c2.metric('Predicted +24h Fix', f'{lat+dlat_p:.2f}, {lon+dlon_p:.2f}')
c3.metric('Conformal 90% Cone', f'{cone_90} km')
if abstain: c4.error('GATE: ABSTAIN (High Uncertainty)')
else: c4.success('GATE: TRUST GUIDANCE')

fig = go.Figure(go.Scattergeo(lat=[lat_18, lat_12, lat_6, lat, lat+dlat_p], lon=[lon_18, lon_12, lon_6, lon, lon+dlon_p], mode='lines+markers+text', line=dict(color='red', width=3), text=['-18h', '-12h', '-6h', 'T+0', '+24h']))
fig.update_geos(projection_type='mercator', showland=True, landcolor='#e6e6e6', showocean=True, oceancolor='#d4e6f1', lataxis_range=[lat-10, lat+10], lonaxis_range=[lon-12, lon+12])
st.plotly_chart(fig, use_container_width=True)
