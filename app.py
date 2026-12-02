"""
갯벌 안전 예측 서비스 — 전남 연안 조위 예보 기반

Flow:
  1. 접속 즉시: 오늘(KST) + 내 위치에서 가장 가까운 갯벌 결과 표시
     (위치 권한 거부·50km 밖이면 대표 갯벌)
  2. 지도에서 갯벌 마커를 누르거나, 아무 지점이나 눌러 위치 변경
  3. 하루 타임라인: 들어가도 되는/안 되는 시간 구간 + 색 구간 그래프
"""
import os
import sys
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import folium
from streamlit_folium import st_folium
from streamlit_js_eval import get_geolocation
from global_land_mask import globe
from datetime import datetime, timedelta, timezone, time as dtime

sys.path.insert(0, os.path.dirname(__file__))
import fetch_weather
import predict as pred_module

st.set_page_config(
    page_title='갯벌 안전 예측',
    page_icon='🌊',
    layout='wide',
)

# ── 상수 ─────────────────────────────────────────────────────────────────────
KST = timezone(timedelta(hours=9))   # 한국은 서머타임 없음 → 고정 +9h

# 이름: (위도, 경도, 조위관측소 有無, 지도 라벨)
# 🌿 = 관측소 없는 갯벌 (임의 좌표 예측)  📡 = 조위관측소 위치 (관측 데이터 보유)
SITES = {
    # ── 관측소 없는 갯벌 ──────────────────────────────────────
    '순천만 갯벌':           (34.90, 127.47, False, '순천만'),
    '벌교 갯벌 (꼬막 체험)': (34.84, 127.35, False, '벌교'),
    '여자만 갯벌':           (34.70, 127.60, False, '여자만'),
    '강진만 갯벌':           (34.60, 126.78, False, '강진만'),
    '해남 화원 갯벌':        (34.57, 126.60, False, '해남 화원'),
    '신안 증도 갯벌':        (35.00, 126.14, False, '신안 증도'),
    '무안 황토 갯벌':        (34.99, 126.44, False, '무안'),
    '함평 돌머리해수욕장':   (35.05, 126.42, False, '함평'),
    # ── 조위관측소 위치 ──────────────────────────────────────
    '목포 (조위관측소)':     (34.779722, 126.375556, True, '목포'),
    '여수 (조위관측소)':     (34.747222, 127.765556, True, '여수'),
    '완도 (조위관측소)':     (34.315556, 126.759722, True, '완도'),
    '진도 (조위관측소)':     (34.377778, 126.308611, True, '진도'),
    '고흥발포 (조위관측소)': (34.481111, 127.342778, True, '고흥발포'),
    '흑산도 (조위관측소)':   (34.684167, 125.435556, True, '흑산도'),
}


def site_icon(name: str) -> str:
    return '📡' if SITES[name][2] else '🌿'
DEFAULT_SITE = '신안 증도 갯벌'
MAX_DAYS_AHEAD = 3                 # 날짜는 오늘 ~ 3일 후까지만 (기상 예보 72시간)
NEAR_KM = 50                      # 이 거리 안에 갯벌이 있어야 '내 근처'로 자동 선택
CUSTOM_LABEL = '📌 지도에서 고른 지점'
LAT_RANGE, LON_RANGE = (33.0, 36.5), (124.0, 130.0)   # 모델이 다룰 수 있는 범위
COAST_KM = 3                      # 이 반경 안에 바다가 있어야 갯벌·바닷가로 인정 (내륙 클릭 차단)

COLOR_HEX = {'green': '#28a745', 'orange': '#fd7e14', 'red': '#dc3545'}
STATUS_WORD = {'green': '안전', 'orange': '주의', 'red': '위험'}


def now_kst() -> datetime:
    """서버 시간대(Streamlit Cloud = UTC)와 무관하게 한국 시각 반환 (tz-naive)."""
    return datetime.now(KST).replace(tzinfo=None)


def _dist(lat1, lon1, lat2, lon2) -> float:
    return pred_module._haversine_km(lat1, lon1, lat2, lon2)


def is_near_sea(lat, lon, km: float = COAST_KM) -> bool:
    """클릭 지점 주변 km 반경(7×7 격자)에 바다 칸이 하나라도 있으면 True.

    지도 데이터(1km 해상도)에서 갯벌은 육지로 잡힐 수 있어서
    그 점 하나만 보지 않고 주변에 바다가 있는지로 판정한다.
    """
    d = np.linspace(-km, km, 7)
    la, lo = np.meshgrid(lat + d / 111.0, lon + d / (111.0 * np.cos(np.radians(lat))))
    return bool(globe.is_ocean(la, lo).any())


def nearest_site(lat, lon) -> tuple[str, float]:
    name = min(SITES, key=lambda s: _dist(lat, lon, SITES[s][0], SITES[s][1]))
    return name, _dist(lat, lon, SITES[name][0], SITES[name][1])


# ── 계산 (캐시) ──────────────────────────────────────────────────────────────
@st.cache_data(ttl=1800, show_spinner=False)
def load_weather():
    return fetch_weather.fetch_all_stations()


@st.cache_data(ttl=600, show_spinner=False)
def site_status_at(hour_key: str) -> dict:
    """모든 갯벌의 해당 시각 안전 등급 (지도 마커 색상용, 천문조 기준)."""
    t0 = pd.Timestamp(hour_key)
    times = pd.date_range(t0, periods=19, freq='10min')
    out = {}
    for name, (la, lo, *_) in SITES.items():
        a = pred_module.compute_astro_tide(la, lo, times)
        out[name] = pred_module.safety_level(float(np.max(a) - a[0]))[1]
    return out


@st.cache_data(ttl=1800, show_spinner=False)
def compute_day(lat, lon, day):
    daily_df = pred_module.compute_daily_safety(lat, lon, day)
    times = pd.date_range(datetime.combine(day, dtime()), periods=25, freq='h')   # 0시~24시
    astro = pred_module.compute_astro_tide(lat, lon, times)
    return daily_df, astro


def surge_at(weather_df, t: datetime, lat, lon) -> float | None:
    """폭풍해일(cm). 기상 예보 범위 밖(직전 24h 기상 필요)이면 None."""
    if weather_df is None:
        return None
    t_min, t_max = weather_df['관측시간'].min(), weather_df['관측시간'].max()
    ts = pd.Timestamp(t).floor('h')
    if ts - timedelta(hours=24) < t_min or ts > t_max:
        return None
    return pred_module.predict_surge(weather_df, t, lat, lon)


# ── 세션 상태 초기화 ─────────────────────────────────────────────────────────
ss = st.session_state
if 'sel' not in ss:
    la, lo = SITES[DEFAULT_SITE][:2]
    ss.sel = {'name': DEFAULT_SITE, 'lat': la, 'lon': lo}
    ss.loc_msg = ('info', '대표 갯벌을 보여드리고 있어요. 위치 권한을 허용하면 가까운 갯벌로 바뀌어요.')
    ss.manual = False          # 사용자가 직접 고른 뒤에는 자동 위치로 덮어쓰지 않음
    ss.geo_req = 0             # 0 = 접속 시 자동 요청, 이후 '내 위치' 버튼마다 +1
    ss.geo_done = -1
    ss.user_loc = None
    ss.prev_obj_click = None
    ss.prev_map_click = None


def select_site(name: str, manual: bool = True):
    la, lo = SITES[name][:2]
    ss.sel = {'name': name, 'lat': la, 'lon': lo}
    ss.manual = ss.manual or manual


# ── 내 위치 (브라우저 위치 권한) ─────────────────────────────────────────────
geo = get_geolocation(component_key=f'geo_{ss.geo_req}')
if geo is not None and ss.geo_done != ss.geo_req:
    ss.geo_done = ss.geo_req
    explicit = ss.geo_req > 0          # 버튼으로 요청한 경우엔 수동 선택도 덮어씀
    if 'coords' in geo:
        ulat, ulon = geo['coords']['latitude'], geo['coords']['longitude']
        ss.user_loc = (ulat, ulon)
        name, d = nearest_site(ulat, ulon)
        if d <= NEAR_KM:
            if explicit or not ss.manual:
                select_site(name, manual=False)
            ss.loc_msg = ('success', f'📍 내 위치에서 가장 가까운 갯벌이에요 ({d:.0f}km)')
        else:
            ss.loc_msg = ('info', f'내 위치 근처({NEAR_KM}km 이내)에 지원하는 갯벌이 없어 대표 갯벌을 보여드려요. '
                                  f'(가장 가까운 {name}까지 {d:.0f}km)')
    else:
        ss.loc_msg = ('info', '위치 정보를 받지 못해 대표 갯벌을 보여드려요. 지도에서 직접 골라 보세요.')

# ── 헤더 ─────────────────────────────────────────────────────────────────────
st.title('🌊 갯벌, 지금 들어가도 될까?')
st.caption('전남 연안 갯벌의 물때를 예측해 안전한 시간을 알려드려요. 지도에서 갯벌을 누르거나 아무 바닷가나 눌러 보세요.')

today = now_kst().date()
now_hour_key = now_kst().replace(minute=0, second=0, microsecond=0).isoformat()
status_now = site_status_at(now_hour_key)

map_col, ctrl_col = st.columns([3, 2], gap='large')

# ── 오른쪽: 위치·날짜 컨트롤 ─────────────────────────────────────────────────
with ctrl_col:
    is_custom = ss.sel['name'] == CUSTOM_LABEL
    options = list(SITES) + ([CUSTOM_LABEL] if is_custom else [])
    ss.site_box = ss.sel['name']

    def _on_box():
        if ss.site_box in SITES:
            select_site(ss.site_box)

    st.selectbox('📍 갯벌 위치', options, key='site_box', on_change=_on_box,
                 format_func=lambda n: n if n == CUSTOM_LABEL else
                 f'{site_icon(n)} {n} — 지금 {STATUS_WORD[status_now[n]]}',
                 help='🌿 관측소 없는 갯벌 — AI가 임의 좌표를 예측 | 📡 조위관측소 — 학습 데이터 보유 위치')

    kind, msg = ss.loc_msg
    (st.success if kind == 'success' else st.info)(msg)

    if st.button('📍 내 위치로 다시 찾기', use_container_width=True):
        ss.geo_req += 1
        st.rerun()

    # 기상 예보(최대 72시간) 범위에 맞춰 오늘 ~ 3일 후까지만 선택 가능
    max_date = today + timedelta(days=MAX_DAYS_AHEAD)
    if 'date' in ss and not (today <= ss.date <= max_date):
        ss.date = today            # 자정을 넘겨 범위를 벗어난 경우 오늘로 되돌림
    selected_date = st.date_input('📅 날짜', value=today, key='date',
                                  min_value=today, max_value=max_date,
                                  help=f'기상 예보가 있는 오늘부터 {MAX_DAYS_AHEAD}일 후까지 고를 수 있어요.')

    lat, lon = ss.sel['lat'], ss.sel['lon']
    if is_custom:
        st.caption(f'선택 좌표: {lat:.4f}°N, {lon:.4f}°E')
    elif not SITES[ss.sel['name']][2]:
        st.caption('🌿 조위관측소가 없는 갯벌이에요. 주변 관측소 데이터로 AI가 추정합니다.')
    else:
        st.caption('📡 조위관측소 위치예요. 실제 관측 데이터로 학습한 지점입니다.')

# ── 왼쪽: 지도 ───────────────────────────────────────────────────────────────
with map_col:
    m = folium.Map(location=[34.65, 126.75], zoom_start=8, control_scale=True)
    lats = [v[0] for v in SITES.values()]
    lons = [v[1] for v in SITES.values()]
    m.fit_bounds([[min(lats) - 0.05, min(lons) - 0.05], [max(lats) + 0.05, max(lons) + 0.05]])

    for name, (la, lo, has_station, short) in SITES.items():
        is_sel = name == ss.sel['name']
        color = COLOR_HEX[status_now[name]]
        folium.CircleMarker(
            location=[la, lo],
            radius=12 if is_sel else 8,
            color='#111' if is_sel else 'white',
            weight=4 if is_sel else 2,
            fill=True, fill_color=color, fill_opacity=0.9,
            tooltip=folium.Tooltip(
                f'<span style="font-size:11px;{"font-weight:700;" if is_sel else ""}">'
                f'{"📡" if has_station else "🌿"} {short}</span>',
                permanent=True, direction='right', offset=(10, 0)),
        ).add_to(m)

    if is_custom:
        folium.Marker([lat, lon], tooltip='📌 고른 지점',
                      icon=folium.Icon(color='purple', icon='map-pin', prefix='fa')).add_to(m)
    if ss.user_loc:
        folium.CircleMarker(ss.user_loc, radius=7, color='white', weight=3,
                            fill=True, fill_color='#1a73e8', fill_opacity=1,
                            tooltip='내 위치').add_to(m)

    map_state = st_folium(
        m, height=430, use_container_width=True, key='map',
        returned_objects=['last_object_clicked', 'last_clicked'],
    )
    st.caption('원 색깔: 🟢 안전 · 🟡 주의 · 🔴 위험 (지금 시각 기준) | 🌿 관측소 없는 갯벌 · 📡 조위관측소 | 테두리 굵은 원 = 선택됨')

# 지도 클릭 처리: 마커 클릭 → 그 갯벌, 빈 곳 클릭 → 그 좌표
if map_state:
    obj = map_state.get('last_object_clicked')
    clk = map_state.get('last_clicked')
    changed = False
    if obj and obj != ss.prev_obj_click:
        ss.prev_obj_click = obj
        name, d = nearest_site(obj['lat'], obj['lng'])
        if d < 1 and name != ss.sel['name']:
            select_site(name)
            changed = True
    elif clk and clk != ss.prev_map_click:
        ss.prev_map_click = clk
        cl, cn = clk['lat'], clk['lng']
        name, d = nearest_site(cl, cn)
        if d < 1:
            if name != ss.sel['name']:
                select_site(name)
                changed = True
        elif not (LAT_RANGE[0] <= cl <= LAT_RANGE[1] and LON_RANGE[0] <= cn <= LON_RANGE[1]):
            st.toast('이 서비스는 전남 연안 근처만 예측할 수 있어요.', icon='⚠️')
        elif not is_near_sea(cl, cn):
            st.toast(f'육지예요. 바다에서 {COAST_KM}km 안쪽의 바닷가나 갯벌을 눌러 주세요.', icon='⚠️')
        else:
            ss.sel = {'name': CUSTOM_LABEL, 'lat': round(cl, 4), 'lon': round(cn, 4)}
            ss.manual = True
            changed = True
    if changed:
        st.rerun()

st.divider()

# ── 계산 ─────────────────────────────────────────────────────────────────────
lat, lon = ss.sel['lat'], ss.sel['lon']
with st.spinner('물때 계산 중...'):
    daily_df, astro_25h = compute_day(lat, lon, selected_date)
    try:
        weather_df, data_date = load_weather()
    except Exception:
        weather_df, data_date = None, None

    base_dt = datetime.combine(selected_date, dtime())
    times_25h = pd.date_range(base_dt, periods=25, freq='h')      # 0시 ~ 24시
    surge_raw = [surge_at(weather_df, t.to_pydatetime(), lat, lon) for t in times_25h]
    surge_25h = np.array([s if s is not None else 0.0 for s in surge_raw])
    tide_25h = astro_25h + surge_25h
    n_no_surge = sum(s is None for s in surge_raw[:24])

# 같은 등급이 이어지는 시간을 구간으로 묶기: [(color, 시작시, 끝시), ...]
colors = list(daily_df['_color'])
runs = []
for h, c in enumerate(colors):
    if runs and runs[-1][0] == c:
        runs[-1][2] = h + 1
    else:
        runs.append([c, h, h + 1])


def _fmt_runs(color: str) -> str:
    spans = [f'{s:02d}:00 ~ {e:02d}:00' for c, s, e in runs if c == color]
    return ' · '.join(spans) if spans else '없음'


# ── 하루 타임라인 ────────────────────────────────────────────────────────────
place = ss.sel['name'] if ss.sel['name'] != CUSTOM_LABEL else '고른 지점'
date_str = selected_date.strftime('%m월 %d일')
st.subheader(f'📅 {place} · {date_str} 갯벌 들어가도 되는 시간')

if weather_df is None:
    st.warning('기상 예보를 불러오지 못해 **날씨 영향(폭풍해일) 없이 천문조만으로** 계산했어요. 잠시 후 새로고침해 보세요.')
elif n_no_surge == 24:
    st.info('이 날짜는 기상 예보를 받지 못해 **날씨 영향 없이 천문조만으로** 계산했어요.')
elif n_no_surge > 0:
    st.info(f'일부 시간({n_no_surge}시간)은 기상 예보 범위 밖이라 천문조만으로 계산했어요.')

# 지금 상태 한 줄 (오늘일 때)
if selected_date == today:
    h_now = now_kst().hour
    c_now = colors[h_now]
    run_now = next(r for r in runs if r[1] <= h_now < r[2])
    st.markdown(
        f'<div style="font-size:20px;font-weight:700;margin:4px 0 12px;color:{COLOR_HEX[c_now]};">'
        f'지금({h_now}시)은 {STATUS_WORD[c_now]} — {run_now[2]:02d}:00까지 이어져요</div>',
        unsafe_allow_html=True,
    )

st.markdown(f"""
<div style="display:flex;flex-direction:column;gap:8px;margin-bottom:12px;font-size:17px;">
  <div style="border-left:6px solid {COLOR_HEX['green']};padding:6px 12px;background:rgba(40,167,69,0.12);border-radius:6px;">
    <b style="color:{COLOR_HEX['green']};">✅ 들어가도 되는 시간</b>&nbsp;&nbsp;<b>{_fmt_runs('green')}</b></div>
  <div style="border-left:6px solid {COLOR_HEX['orange']};padding:6px 12px;background:rgba(253,126,20,0.12);border-radius:6px;">
    <b style="color:{COLOR_HEX['orange']};">⚠️ 짧게만 (주의)</b>&nbsp;&nbsp;<b>{_fmt_runs('orange')}</b></div>
  <div style="border-left:6px solid {COLOR_HEX['red']};padding:6px 12px;background:rgba(220,53,69,0.12);border-radius:6px;">
    <b style="color:{COLOR_HEX['red']};">🚫 들어가면 안 되는 시간</b>&nbsp;&nbsp;<b>{_fmt_runs('red')}</b></div>
</div>
""", unsafe_allow_html=True)

fig = go.Figure()
band_rgba = {
    'green':  'rgba(40,167,69,0.45)',
    'orange': 'rgba(253,126,20,0.45)',
    'red':    'rgba(220,53,69,0.45)',
}
for c, s, e in runs:
    fig.add_vrect(x0=times_25h[s], x1=times_25h[e], fillcolor=band_rgba[c],
                  layer='below', line_width=0)
    if e - s >= 2:   # 2시간 이상 구간에만 글자 표시 (좁으면 겹침)
        fig.add_annotation(
            x=times_25h[s] + (times_25h[e] - times_25h[s]) / 2, y=1.0,
            xref='x', yref='paper', yanchor='bottom', showarrow=False,
            text=f'<b>{STATUS_WORD[c]}</b>',
            font=dict(size=15, color=COLOR_HEX[c]),
        )
fig.add_trace(go.Scatter(
    x=times_25h, y=tide_25h, name='예측 조위',
    line=dict(color='#1f3b73', width=3),
    hovertemplate='%{x|%H:%M}  물높이 %{y:.0f} cm<extra></extra>',
))
if selected_date == today:
    fig.add_vline(x=pd.Timestamp(now_kst()), line_width=2, line_dash='dash', line_color='#555')
    fig.add_annotation(x=pd.Timestamp(now_kst()), y=0, yref='paper', yanchor='top',
                       text='<b>지금</b>', showarrow=False, font=dict(size=13), yshift=-28)

tick_vals = [times_25h[h] for h in range(0, 25, 2)]
fig.update_layout(
    xaxis=dict(
        tickvals=tick_vals, ticktext=[f'{h}시' for h in range(0, 25, 2)],
        tickfont=dict(size=15), range=[times_25h[0], times_25h[24]],
        showgrid=True, gridcolor='rgba(0,0,0,0.12)', fixedrange=True,
    ),
    yaxis=dict(title='물높이 (cm)', tickfont=dict(size=13), fixedrange=True),
    height=380, margin=dict(l=60, r=20, t=40, b=50),
    showlegend=False, dragmode=False,
)
st.plotly_chart(fig, use_container_width=True,
                config={'displayModeBar': False, 'scrollZoom': False,
                        'doubleClick': False, 'staticPlot': False})
st.caption('색 구간 = 그 시각에 들어갔을 때 3시간 동안 물이 얼마나 차오르는지 '
           '(🟢 50cm 미만 · 🟡 50~100cm · 🔴 100cm 이상)')

# 폭풍해일 고정 안내 (항상 표시)
st.info('ℹ️ **폭풍해일 주의**: 기압·바람 등 기상 조건에 따라 특정 시간대에 조위가 갑자기 높아질 수 있습니다. AI 추정 참고용으로만 활용하세요.')

# 날씨 영향이 큰 시간대 경고
big_surge = [h for h in range(24) if abs(surge_25h[h]) > 20]
if big_surge:
    peak = max(big_surge, key=lambda h: abs(surge_25h[h]))
    peak_val = abs(surge_25h[peak])
    start = max(0, peak - 1)
    end   = min(23, peak + 2)
    st.warning(
        f'⚠️ **날씨 영향 주의**: {start:02d}시~{end:02d}시경 날씨 때문에 바닷물 높이가 '
        f'최대 약 {peak_val:.0f}cm {"더 높아질" if surge_25h[peak] > 0 else "낮아질"} 것으로 예측돼요 (AI 추정, 참고용)'
    )

# ── 서비스 설명 / 메타 정보 ──────────────────────────────────────────────────
with st.expander('ℹ️ 이 예측은 어떻게 만들었나요?'):
    st.markdown("""
    | 구성 | 내용 |
    |------|------|
    | 🌙 천문조 | 달·해의 인력으로 생기는 규칙적인 물때. 가까운 조위관측소의 조화상수(utide)로 계산 |
    | 🌬️ 폭풍해일 | 기압·바람 때문에 생기는 추가 물높이. 6개 관측소 위치의 Open-Meteo 기상 예보 + LightGBM AI |
    | 📍 임의 지점 | 관측소가 없는 갯벌도 좌표만 있으면 두 값을 더해 예측 |
    | ✅ 판정 기준 | 들어간 뒤 3시간 동안 물이 50cm 미만 상승 → 안전, 50~100cm → 주의, 100cm 이상 → 위험 |
    """)

near = pred_module.nearest_station(lat, lon)
dist_km = _dist(lat, lon, pred_module.STATIONS[near]['lat'], pred_module.STATIONS[near]['lon'])
if dist_km > 60:
    st.warning(f'선택한 지점이 가장 가까운 조위관측소({near})에서 {dist_km:.0f}km 떨어져 있어 정확도가 낮을 수 있어요.')
st.caption(
    f'🗺️ 천문조 기준 관측소: **{near}** ({dist_km:.1f} km) | '
    f'AI 모델: LightGBM (LOSO 조위 R²=0.936) | '
    f'기상 예보: {data_date or "불러오기 실패"}'
)
st.caption('⚠️ 수업 프로젝트 결과물로 참고용입니다. 실제 갯벌에 들어갈 때는 국립해양조사원 물때표와 해경 안내를 꼭 확인하세요.')

# ── 예측 한계 ─────────────────────────────────────────────────────────────────
with st.expander('이 예측의 한계 — 반드시 읽을 것'):
    st.markdown("""
    - **예측 범위**: 오늘부터 최대 3일 후까지, 전남 연안 6개 관측소 기반
    - **관측소 없는 갯벌**: 가장 가까운 관측소의 기상 데이터로 추정 — 거리가 멀수록 오차 증가
    - **폭풍해일 한계**: 태풍 등 극단적 기상 상황은 과소 예측될 수 있음 (학습 사례 부족)
    """)

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption('국립목포대학교 AI소프트웨어프로젝트Lab | 4팀 (장성호·최연경·유동석) | 지도교수: 조용호')
