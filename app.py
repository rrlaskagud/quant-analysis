"""
[실행 및 모바일 무료 배포 방법]
1. 패키지 설치:
   pip install streamlit yfinance pandas numpy plotly
2. PC 로컬 실행:
   streamlit run app.py
3. 모바일에서도 언제든 접속하기 (무료):
   - 이 파일(app.py)과 requirements.txt를 GitHub 저장소에 업로드
   - https://share.streamlit.io 접속 -> GitHub 연결 후 Deploy
   - 생성된 URL을 스마트폰 브라우저에서 열고 '홈 화면에 추가'
"""

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ==============================================================================
# 1. 페이지 설정 (모바일/PC 반응형)
# ==============================================================================
st.set_page_config(
    page_title="QuantView | BWI · ADX · OBV",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed"  # 모바일에서 첫 화면이 깔끔하도록 접어둠
)

# ==============================================================================
# 2. 데이터 로드 및 지표 계산 함수 (캐싱 적용으로 고속 조회)
# ==============================================================================
@st.cache_data(ttl=600, show_spinner=False)
def load_stock_data(ticker: str, period: str = "1y") -> pd.DataFrame:
    df = yf.download(ticker, period=period, interval="1d", auto_adjust=False, progress=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df[['High', 'Low', 'Close', 'Volume']].dropna().copy()


def calculate_indicators(
    df: pd.DataFrame,
    bwi_period: int = 20,
    bwi_std: float = 2.5,
    z_window: int = 60,
    bwi_bb_std: float = 2.0,
    adx_period: int = 14,
    obv_period: int = 10,
) -> pd.DataFrame:
    d = df.copy()

    # 1) 주가 볼린저 밴드 & BWI
    sma = d['Close'].rolling(window=bwi_period).mean()
    std = d['Close'].rolling(window=bwi_period).std(ddof=0)
    d['BB_Middle'] = sma
    d['BB_Upper'] = sma + (bwi_std * std)
    d['BB_Lower'] = sma - (bwi_std * std)
    d['BWI'] = (d['BB_Upper'] - d['BB_Lower']) / sma

    # 2) BWI의 볼린저 밴드 & BWI Z-Score
    bwi_mean = d['BWI'].rolling(window=z_window).mean()
    bwi_s = d['BWI'].rolling(window=z_window).std(ddof=0)
    d['BWI_Mean'] = bwi_mean
    d['BWI_BB_Upper'] = bwi_mean + (bwi_bb_std * bwi_s)
    d['BWI_BB_Lower'] = (bwi_mean - (bwi_bb_std * bwi_s)).clip(lower=0)
    d['BWI_Zscore'] = (d['BWI'] - bwi_mean) / bwi_s.replace(0, np.nan)

    # 3) ADX (Wilder's Smoothing)
    high, low, close = d['High'], d['Low'], d['Close']
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)

    up_move = high - high.shift(1)
    down_move = low.shift(1) - low
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=d.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=d.index)

    tr_s = tr.ewm(alpha=1 / adx_period, min_periods=adx_period, adjust=False).mean()
    p_di = 100 * (plus_dm.ewm(alpha=1 / adx_period, min_periods=adx_period, adjust=False).mean() / tr_s)
    m_di = 100 * (minus_dm.ewm(alpha=1 / adx_period, min_periods=adx_period, adjust=False).mean() / tr_s)
    dx = 100 * ((p_di - m_di).abs() / (p_di + m_di).replace(0, np.nan))

    d['+DI'] = p_di
    d['-DI'] = m_di
    d['ADX'] = dx.ewm(alpha=1 / adx_period, min_periods=adx_period, adjust=False).mean()

    # 4) OBV & Signal
    direction = np.sign(d['Close'].diff()).fillna(0)
    d['OBV'] = (direction * d['Volume']).cumsum()
    d['OBV_Signal'] = d['OBV'].rolling(window=obv_period).mean()

    # 기울기 (스코어링용)
    d['Z_slope'] = d['BWI_Zscore'].diff()
    d['ADX_slope'] = d['ADX'].diff()

    return d


def calculate_score(d: pd.DataFrame) -> dict:
    last = d.iloc[-1]
    close = float(last['Close'])
    upper = float(last['BB_Upper']) if pd.notna(last['BB_Upper']) else close
    lower = float(last['BB_Lower']) if pd.notna(last['BB_Lower']) else close

    upside_pct = max(0.0, (upper - close) / close * 100)
    downside_pct = max(0.1, (close - lower) / close * 100)
    rr_ratio = upside_pct / downside_pct
    squeeze_pot = (float(last['BWI_Mean']) / 2) * 100 if pd.notna(last['BWI_Mean']) else 0.0

    # 1) 변동성 에너지 (25점)
    z = float(last['BWI_Zscore']) if pd.notna(last['BWI_Zscore']) else 0.0
    z_slope = float(last['Z_slope']) if pd.notna(last['Z_slope']) else 0.0
    if z <= -1.0:
        s_vol = 25 if z_slope > 0 else 20
    elif -1.0 < z <= 1.0:
        s_vol = 18 if z_slope > 0 else 14
    elif 1.0 < z <= 1.5:
        s_vol = 10
    else:
        s_vol = 3

    # 2) 추세 강도 (25점)
    adx = float(last['ADX']) if pd.notna(last['ADX']) else 0.0
    adx_slope = float(last['ADX_slope']) if pd.notna(last['ADX_slope']) else 0.0
    if 25 <= adx < 45:
        s_adx = 25 if adx_slope > 0 else 20
    elif adx < 25:
        s_adx = 20 if adx_slope > 0 else 6
    elif 45 <= adx < 50:
        s_adx = 15
    else:
        s_adx = 8 if adx_slope < 0 else 10

    # 3) 수급 방향성 (30점)
    obv_val = float(last['OBV'])
    obv_sig = float(last['OBV_Signal']) if pd.notna(last['OBV_Signal']) else obv_val
    obv_bull = obv_val > obv_sig
    di_bull = float(last['+DI']) > float(last['-DI']) if pd.notna(last['+DI']) else False
    if obv_bull:
        s_obv = 30 if di_bull else 22
    else:
        s_obv = 10 if di_bull else 2

    # 4) 손익비 R/R (20점)
    if rr_ratio >= 2.0:
        s_rr = 20
    elif rr_ratio >= 1.5:
        s_rr = 16
    elif rr_ratio >= 1.0:
        s_rr = 12
    else:
        s_rr = 5

    total = s_vol + s_adx + s_obv + s_rr
    if total >= 75:
        signal = "강력 관심 (Breakout/Trend)"
    elif total >= 50:
        signal = "관심 / 보유 (Hold/Watch)"
    else:
        signal = "관망 / 주의 (Wait/Caution)"

    return {
        "total": total,
        "signal": signal,
        "z": z,
        "adx": adx,
        "obv_bull": obv_bull,
        "upside": upside_pct,
        "downside": downside_pct,
        "rr": rr_ratio,
        "squeeze_pot": squeeze_pot,
    }


# ==============================================================================
# 3. 사이드바 (지표 파라미터 설정)
# ==============================================================================
with st.sidebar:
    st.header("⚙️ 지표 설정")
    period = st.selectbox("조회 기간", ["6mo", "1y", "2y", "3y"], index=1)
    st.divider()
    bwi_period = st.number_input("BWI 기간 (N)", min_value=5, max_value=100, value=20)
    bwi_std = st.number_input("BWI 시그마 (K)", min_value=0.5, max_value=5.0, value=2.5, step=0.1)
    z_window = st.number_input("BWI BB / Z-Score 기간", min_value=10, max_value=200, value=60)
    bwi_bb_std = st.number_input("BWI BB 시그마", min_value=0.5, max_value=4.0, value=2.0, step=0.1)
    st.divider()
    adx_period = st.number_input("ADX 기간", min_value=5, max_value=50, value=14)
    obv_period = st.number_input("OBV Signal 기간", min_value=2, max_value=60, value=10)

# ==============================================================================
# 4. 상단 타이틀 및 종목 검색
# ==============================================================================
st.title("📈 QuantView 주가분석")
st.caption("BWI · BWI Z-Score · ADX · OBV 기반 스코어링 대시보드 (PC / 모바일 최적화)")

col_search, col_btn = st.columns([4, 1])
with col_search:
    ticker = st.text_input(
        "티커 입력 (한국: .KS / .KQ, 미국: AAPL, TSLA 등)",
        value="005930.KS",
        label_visibility="collapsed",
        placeholder="예: 005930.KS, 000660.KS, AAPL, NVDA"
    ).strip().upper()
with col_btn:
    run_btn = st.button("조회", type="primary", use_container_width=True)

if not ticker:
    st.stop()

with st.spinner(f"'{ticker}' 데이터를 불러오는 중..."):
    raw_df = load_stock_data(ticker, period=period)

if raw_df.empty:
    st.error(f"'{ticker}' 데이터를 찾을 수 없습니다. 티커명을 다시 확인해 주세요. (예: 삼성전자 `005930.KS`, 애플 `AAPL`)")
    st.stop()

d = calculate_indicators(
    raw_df, bwi_period, bwi_std, z_window, bwi_bb_std, adx_period, obv_period
)
sc = calculate_score(d)
last = d.iloc[-1]

# ==============================================================================
# 5. 핵심 지표 & 스코어링 요약 카드
# ==============================================================================
st.subheader(f"📌 {ticker} 요약 ({d.index[-1].strftime('%Y-%m-%d')})")

m1, m2, m3, m4 = st.columns(4)
m1.metric("종가 (Close)", f"{last['Close']:,.2f}" if not ticker.endswith(('.KS', '.KQ')) else f"{last['Close']:,.0f}")
m2.metric("고가 (High)", f"{last['High']:,.2f}" if not ticker.endswith(('.KS', '.KQ')) else f"{last['High']:,.0f}")
m3.metric("저가 (Low)", f"{last['Low']:,.2f}" if not ticker.endswith(('.KS', '.KQ')) else f"{last['Low']:,.0f}")
m4.metric("종합 스코어", f"{sc['total']} / 100", sc['signal'])

k1, k2, k3, k4 = st.columns(4)
k1.metric("BWI / Z-Score", f"{last['BWI']*100:.2f}%", f"Z: {sc['z']:.2f}")
adx_label = "과열/소진" if sc['adx'] >= 50 else ("추세 진행" if sc['adx'] >= 25 else "비추세/횡보")
k2.metric("ADX (추세강도)", f"{sc['adx']:.1f}", adx_label)
k3.metric("OBV vs Signal", "매수 우위 ▲" if sc['obv_bull'] else "매도 우위 ▼", f"{last['OBV']/1e6:.2f}M")
k4.metric("BWI 손익비(R/R)", f"{sc['rr']:.2f}", f"+{sc['upside']:.1f}% / -{sc['downside']:.1f}%")

st.divider()

# ==============================================================================
# 6. 차트 1: 주가 (고가, 저가, 종가 & 볼린저 밴드)
# ==============================================================================
fig_price = go.Figure()
fig_price.add_trace(go.Scatter(x=d.index, y=d['Close'], name='종가(Close)', line=dict(color='#2962ff', width=2)))
fig_price.add_trace(go.Scatter(x=d.index, y=d['High'], name='고가(High)', line=dict(color='rgba(38,166,154,0.55)', width=1, dash='dot')))
fig_price.add_trace(go.Scatter(x=d.index, y=d['Low'], name='저가(Low)', line=dict(color='rgba(239,83,80,0.55)', width=1, dash='dot')))
fig_price.add_trace(go.Scatter(x=d.index, y=d['BB_Upper'], name='BB 상단', line=dict(color='rgba(148,163,184,0.6)', width=1)))
fig_price.add_trace(go.Scatter(x=d.index, y=d['BB_Lower'], name='BB 하단', line=dict(color='rgba(148,163,184,0.6)', width=1)))
fig_price.update_layout(
    title="1. 주가 차트 (고가 · 저가 · 종가 & 볼린저 밴드)",
    template="plotly_dark",
    height=380,
    hovermode="x unified",
    margin=dict(l=10, r=10, t=40, b=10),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
)
st.plotly_chart(fig_price, use_container_width=True)

# ==============================================================================
# 7. 차트 2: BWI + BWI 볼린저 밴드 (좌축) & BWI Z-Score (우축)
# ==============================================================================
fig_bwi = make_subplots(specs=[[{"secondary_y": True}]])
fig_bwi.add_trace(go.Scatter(x=d.index, y=d['BWI'], name='BWI', line=dict(color='#22d3ee', width=2)), secondary_y=False)
fig_bwi.add_trace(go.Scatter(x=d.index, y=d['BWI_BB_Upper'], name='BWI BB 상단', line=dict(color='rgba(148,163,184,0.6)', width=1, dash='dash')), secondary_y=False)
fig_bwi.add_trace(go.Scatter(x=d.index, y=d['BWI_Mean'], name='BWI 평균', line=dict(color='rgba(148,163,184,0.35)', width=1)), secondary_y=False)
fig_bwi.add_trace(go.Scatter(x=d.index, y=d['BWI_BB_Lower'], name='BWI BB 하단', line=dict(color='rgba(148,163,184,0.6)', width=1, dash='dash')), secondary_y=False)
fig_bwi.add_trace(go.Scatter(x=d.index, y=d['BWI_Zscore'], name='BWI Z-Score', line=dict(color='#e879f9', width=1.8)), secondary_y=True)

fig_bwi.update_layout(
    title="2. BWI + BWI 볼린저 밴드 (좌축) & BWI Z-Score (우축)",
    template="plotly_dark",
    height=330,
    hovermode="x unified",
    margin=dict(l=10, r=10, t=40, b=10),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
)
fig_bwi.update_yaxes(title_text="BWI", secondary_y=False, color="#22d3ee")
fig_bwi.update_yaxes(title_text="Z-Score", secondary_y=True, color="#e879f9")
st.plotly_chart(fig_bwi, use_container_width=True)

# ==============================================================================
# 8. 차트 3 & 4: ADX / OBV 분리 표시
# ==============================================================================
c_adx, c_obv = st.columns(2)

with c_adx:
    fig_adx = go.Figure()
    fig_adx.add_trace(go.Scatter(x=d.index, y=d['ADX'], name='ADX', line=dict(color='#fbbf24', width=2)))
    fig_adx.add_trace(go.Scatter(x=d.index, y=d['+DI'], name='+DI', line=dict(color='#26a69a', width=1.2)))
    fig_adx.add_trace(go.Scatter(x=d.index, y=d['-DI'], name='-DI', line=dict(color='#ef5350', width=1.2)))
    fig_adx.add_hline(y=25, line_dash="dash", line_color="rgba(255,255,255,0.35)", annotation_text="25 (추세)")
    fig_adx.add_hline(y=50, line_dash="dash", line_color="rgba(239,83,80,0.6)", annotation_text="50 (과열)")
    fig_adx.update_layout(
        title=f"3. ADX ({adx_period}) & +DI / -DI",
        template="plotly_dark",
        height=300,
        hovermode="x unified",
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        yaxis=dict(range=[0, 100])
    )
    st.plotly_chart(fig_adx, use_container_width=True)

with c_obv:
    fig_obv = go.Figure()
    fig_obv.add_trace(go.Scatter(x=d.index, y=d['OBV'], name='OBV', line=dict(color='#38bdf8', width=2)))
    fig_obv.add_trace(go.Scatter(x=d.index, y=d['OBV_Signal'], name=f'Signal ({obv_period})', line=dict(color='#f97316', width=1.6, dash='dot')))
    fig_obv.update_layout(
        title=f"4. OBV & 시그널선 ({obv_period}일)",
        template="plotly_dark",
        height=300,
        hovermode="x unified",
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig_obv, use_container_width=True)

# ==============================================================================
# 9. 최근 데이터 테이블 (정확한 H/L/C 수치 확인용)
# ==============================================================================
with st.expander("📋 최근 10거래일 상세 수치 보기"):
    show_cols = ['High', 'Low', 'Close', 'BWI', 'BWI_Zscore', '+DI', '-DI', 'ADX', 'OBV', 'OBV_Signal']
    st.dataframe(d[show_cols].tail(10).sort_index(ascending=False).round(4), use_container_width=True)