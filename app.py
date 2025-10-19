"""
Binance Futures Trading Bot - Single File Version
All-in-One Complete Trading System
"""

import streamlit as st
import ccxt
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ==================== PAGE CONFIG ====================
st.set_page_config(
    page_title="Ultimate Trading Bot",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== CUSTOM CSS ====================
st.markdown("""
<style>
    .stMetric {
        background-color: #1e1e1e;
        padding: 10px;
        border-radius: 5px;
    }
    .profit {color: #00ff00;}
    .loss {color: #ff0000;}
</style>
""", unsafe_allow_html=True)

# ==================== SESSION STATE ====================
def init_session_state():
    defaults = {
        'api_key': '',
        'api_secret': '',
        'telegram_token': '',
        'telegram_chat_id': '',
        'auto_trading_enabled': False,
        'max_positions': 3,
        'risk_per_trade': 2.0,
        'trades_history': [],
        'active_positions': [],
        'total_pnl': 0.0,
        'last_scan': None,
        'last_signals': []
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

init_session_state()

# ==================== EXCHANGE FUNCTIONS ====================
@st.cache_resource
def get_exchange(api_key, api_secret, testnet=True):
    """Initialize Binance exchange"""
    try:
        options = {
            'apiKey': api_key,
            'secret': api_secret,
            'enableRateLimit': True,
            'options': {'defaultType': 'future'}
        }
        
        if testnet:
            options['urls'] = {
                'api': {
                    'public': 'https://testnet.binancefuture.com/fapi/v1',
                    'private': 'https://testnet.binancefuture.com/fapi/v1'
                }
            }
        
        exchange = ccxt.binance(options)
        exchange.load_markets()
        return exchange
    except Exception as e:
        st.error(f"❌ Connection error: {e}")
        return None

@st.cache_data(ttl=60)
def fetch_ohlcv(api_key, api_secret, symbol, timeframe='5m', limit=500):
    """Fetch OHLCV data"""
    exchange = get_exchange(api_key, api_secret)
    if not exchange:
        return None
    
    try:
        ohlcv = exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
        df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        return df
    except Exception as e:
        st.error(f"Error fetching data: {e}")
        return None

def get_top_pairs(exchange, num=10):
    """Get top volume pairs"""
    try:
        tickers = exchange.fetch_tickers()
        usdt_pairs = [s for s in tickers.keys() if 'USDT' in s and '/USDT' in s]
        sorted_pairs = sorted(usdt_pairs, key=lambda x: tickers[x].get('quoteVolume', 0), reverse=True)
        return sorted_pairs[:num]
    except:
        return ['BTC/USDT:USDT', 'ETH/USDT:USDT', 'BNB/USDT:USDT']

# ==================== INDICATORS ====================
def calculate_indicators(df):
    """Calculate technical indicators"""
    # EMAs
    df['ema_9'] = df['close'].ewm(span=9, adjust=False).mean()
    df['ema_21'] = df['close'].ewm(span=21, adjust=False).mean()
    df['ema_50'] = df['close'].ewm(span=50, adjust=False).mean()
    
    # RSI
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['rsi'] = 100 - (100 / (1 + rs))
    
    # MACD
    exp1 = df['close'].ewm(span=12, adjust=False).mean()
    exp2 = df['close'].ewm(span=26, adjust=False).mean()
    df['macd'] = exp1 - exp2
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['macd_diff'] = df['macd'] - df['macd_signal']
    
    # Volume
    df['volume_sma'] = df['volume'].rolling(window=20).mean()
    df['volume_ratio'] = df['volume'] / df['volume_sma']
    
    # ATR
    high_low = df['high'] - df['low']
    high_close = np.abs(df['high'] - df['close'].shift())
    low_close = np.abs(df['low'] - df['close'].shift())
    ranges = pd.concat([high_low, high_close, low_close], axis=1)
    true_range = np.max(ranges, axis=1)
    df['atr'] = true_range.rolling(14).mean()
    
    # Bollinger Bands
    df['bb_mid'] = df['close'].rolling(window=20).mean()
    df['bb_std'] = df['close'].rolling(window=20).std()
    df['bb_high'] = df['bb_mid'] + (df['bb_std'] * 2)
    df['bb_low'] = df['bb_mid'] - (df['bb_std'] * 2)
    
    return df

# ==================== SIGNAL GENERATION ====================
def generate_signal(df):
    """Generate trading signal"""
    if len(df) < 200:
        return None
    
    score = 0
    current_price = df['close'].iloc[-1]
    
    # Trend
    if df['ema_9'].iloc[-1] > df['ema_21'].iloc[-1] > df['ema_50'].iloc[-1]:
        score += 3
    elif df['ema_9'].iloc[-1] < df['ema_21'].iloc[-1] < df['ema_50'].iloc[-1]:
        score -= 3
    
    # RSI
    if df['rsi'].iloc[-1] < 30:
        score += 2
    elif df['rsi'].iloc[-1] > 70:
        score -= 2
    
    # MACD
    if df['macd_diff'].iloc[-1] > 0 and df['macd_diff'].iloc[-2] <= 0:
        score += 2
    elif df['macd_diff'].iloc[-1] < 0 and df['macd_diff'].iloc[-2] >= 0:
        score -= 2
    
    # Volume
    if df['volume_ratio'].iloc[-1] > 1.5:
        if df['close'].iloc[-1] > df['open'].iloc[-1]:
            score += 1
        else:
            score -= 1
    
    atr = df['atr'].iloc[-1]
    
    if score >= 5:
        return {
            'direction': 'LONG',
            'entry': current_price,
            'sl': current_price - (2.5 * atr),
            'tp1': current_price + (1.5 * atr),
            'tp2': current_price + (3 * atr),
            'tp3': current_price + (5 * atr),
            'confidence': min(95, 50 + (score * 5)),
            'score': score,
            'atr': atr
        }
    elif score <= -5:
        return {
            'direction': 'SHORT',
            'entry': current_price,
            'sl': current_price + (2.5 * atr),
            'tp1': current_price - (1.5 * atr),
            'tp2': current_price - (3 * atr),
            'tp3': current_price - (5 * atr),
            'confidence': min(95, 50 + (abs(score) * 5)),
            'score': score,
            'atr': atr
        }
    
    return None

# ==================== VISUALIZATION ====================
def create_chart(df, signal=None):
    """Create trading chart"""
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.6, 0.2, 0.2],
        subplot_titles=('Price', 'RSI', 'Volume')
    )
    
    # Candlestick
    fig.add_trace(go.Candlestick(
        x=df['timestamp'],
        open=df['open'],
        high=df['high'],
        low=df['low'],
        close=df['close'],
        name='Price'
    ), row=1, col=1)
    
    # EMAs
    fig.add_trace(go.Scatter(x=df['timestamp'], y=df['ema_9'], name='EMA 9', line=dict(color='cyan', width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df['timestamp'], y=df['ema_21'], name='EMA 21', line=dict(color='orange', width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df['timestamp'], y=df['ema_50'], name='EMA 50', line=dict(color='yellow', width=1)), row=1, col=1)
    
    # Signal markers
    if signal:
        fig.add_hline(y=signal['entry'], line_dash="solid", line_color="white", annotation_text="Entry", row=1, col=1)
        fig.add_hline(y=signal['sl'], line_dash="dash", line_color="red", annotation_text="SL", row=1, col=1)
        fig.add_hline(y=signal['tp3'], line_dash="dash", line_color="green", annotation_text="TP", row=1, col=1)
    
    # RSI
    fig.add_trace(go.Scatter(x=df['timestamp'], y=df['rsi'], name='RSI', line=dict(color='purple')), row=2, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)
    
    # Volume
    colors = ['red' if df['close'].iloc[i] < df['open'].iloc[i] else 'green' for i in range(len(df))]
    fig.add_trace(go.Bar(x=df['timestamp'], y=df['volume'], name='Volume', marker_color=colors), row=3, col=1)
    
    fig.update_layout(height=800, template='plotly_dark', showlegend=True, xaxis_rangeslider_visible=False)
    
    return fig

# ==================== MAIN APP ====================
def main():
    st.title("🚀 Binance Futures Trading Bot")
    st.markdown("**Advanced Trading System - All-in-One Version**")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        with st.expander("🔑 API Settings", expanded=True):
            api_key = st.text_input("API Key", type="password", value=st.session_state.api_key)
            api_secret = st.text_input("API Secret", type="password", value=st.session_state.api_secret)
            testnet = st.checkbox("Use Testnet", value=True)
        
        with st.expander("📊 Scan Settings"):
            timeframe = st.selectbox("Timeframe", ['1m', '3m', '5m', '15m', '30m', '1h'], index=2)
            num_pairs = st.slider("Pairs to Scan", 5, 20, 10)
            min_confidence = st.slider("Min Confidence (%)", 50, 95, 70)
        
        st.markdown("---")
        scan_btn = st.button("🔍 Scan Markets", type="primary", use_container_width=True)
    
    # Main tabs
    tab1, tab2, tab3 = st.tabs(["📊 Dashboard", "📈 Signals", "💼 Portfolio"])
    
    with tab1:
        if not api_key or not api_secret:
            st.info("👈 Enter API credentials in sidebar to start")
            st.markdown("""
            ### 🚀 Getting Started
            1. Get API keys from Binance Testnet: https://testnet.binancefuture.com
            2. Enter credentials in sidebar
            3. Click 'Scan Markets' to find signals
            """)
            return
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total PnL", f"${st.session_state.total_pnl:.2f}")
        col2.metric("Active Positions", len(st.session_state.active_positions))
        col3.metric("Total Trades", len(st.session_state.trades_history))
        
        if st.session_state.trades_history:
            wins = sum(1 for t in st.session_state.trades_history if t.get('pnl', 0) > 0)
            win_rate = wins / len(st.session_state.trades_history) * 100
            col4.metric("Win Rate", f"{win_rate:.1f}%")
        else:
            col4.metric("Win Rate", "0%")
        
        if st.session_state.last_scan:
            st.success(f"✅ Last scan: {st.session_state.last_scan.strftime('%H:%M:%S')}")
    
    with tab2:
        if scan_btn:
            st.session_state.api_key = api_key
            st.session_state.api_secret = api_secret
            
            with st.spinner("🔄 Scanning markets..."):
                exchange = get_exchange(api_key, api_secret, testnet)
                
                if not exchange:
                    st.error("Failed to connect to exchange")
                    return
                
                try:
                    pairs = get_top_pairs(exchange, num_pairs)
                    signals_found = []
                    progress = st.progress(0)
                    
                    for idx, symbol in enumerate(pairs):
                        progress.progress((idx + 1) / len(pairs))
                        
                        df = fetch_ohlcv(api_key, api_secret, symbol, timeframe, 500)
                        
                        if df is not None and len(df) >= 200:
                            df = calculate_indicators(df)
                            signal = generate_signal(df)
                            
                            if signal and signal['confidence'] >= min_confidence:
                                signal['symbol'] = symbol
                                signal['timestamp'] = datetime.now()
                                signal['df'] = df
                                signals_found.append(signal)
                    
                    progress.empty()
                    st.session_state.last_scan = datetime.now()
                    st.session_state.last_signals = signals_found
                    
                    if signals_found:
                        st.success(f"🎯 Found {len(signals_found)} signals!")
                    else:
                        st.info("No signals found. Try adjusting settings.")
                
                except Exception as e:
                    st.error(f"Scan error: {e}")
        
        # Display signals
        if st.session_state.last_signals:
            for signal in sorted(st.session_state.last_signals, key=lambda x: x['confidence'], reverse=True):
                emoji = '🟢' if signal['direction'] == 'LONG' else '🔴'
                
                with st.expander(f"{emoji} {signal['symbol']} - {signal['direction']} ({signal['confidence']:.1f}%)", expanded=True):
                    col1, col2 = st.columns([2, 1])
                    
                    with col1:
                        chart = create_chart(signal['df'], signal)
                        st.plotly_chart(chart, use_container_width=True)
                    
                    with col2:
                        st.markdown("### 📊 Trade Setup")
                        st.metric("Entry", f"${signal['entry']:.4f}")
                        st.metric("Stop Loss", f"${signal['sl']:.4f}")
                        st.metric("TP1", f"${signal['tp1']:.4f}")
                        st.metric("TP2", f"${signal['tp2']:.4f}")
                        st.metric("TP3", f"${signal['tp3']:.4f}")
                        
                        rr = abs((signal['tp3'] - signal['entry']) / (signal['entry'] - signal['sl']))
                        st.metric("Risk/Reward", f"{rr:.2f}:1")
                        
                        st.markdown("---")
                        st.markdown(f"**Score:** {signal['score']}")
                        st.markdown(f"**ATR:** ${signal['atr']:.4f}")
        else:
            st.info("Click 'Scan Markets' to find trading signals")
    
    with tab3:
        st.subheader("💼 Portfolio")
        
        if api_key and api_secret:
            exchange = get_exchange(api_key, api_secret, testnet)
            if exchange:
                try:
                    balance = exchange.fetch_balance()
                    col1, col2, col3 = st.columns(3)
                    col1.metric("USDT Balance", f"${balance['USDT']['free']:.2f}")
                    col2.metric("Total Equity", f"${balance['USDT']['total']:.2f}")
                    col3.metric("Used Margin", f"${balance['USDT']['used']:.2f}")
                except Exception as e:
                    st.error(f"Error fetching balance: {e}")
        else:
            st.warning("Enter API credentials to view portfolio")

if __name__ == "__main__":
    main()
