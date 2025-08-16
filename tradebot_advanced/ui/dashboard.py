# ui/dashboard.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import os

st.set_page_config(page_title="TradeBot Dashboard", layout="wide")

st.title('🤖 TradeBot Advanced Dashboard')

# Sidebar
st.sidebar.header("Settings")
refresh_rate = st.sidebar.slider("Refresh rate (seconds)", 5, 60, 30)
auto_refresh = st.sidebar.checkbox("Auto refresh", value=True)

if auto_refresh:
    st.empty()
    st.rerun()

# Main content
col1, col2 = st.columns([2, 1])

with col1:
    st.header("📊 Trading Activity")
    
    # Decisions log
    decisions_csv = 'data/decisions_log.csv'
    if os.path.exists(decisions_csv):
        df_decisions = pd.read_csv(decisions_csv)
        df_decisions['timestamp'] = pd.to_datetime(df_decisions['timestamp'])
        
        # Show recent decisions
        st.subheader("Recent Decisions")
        recent_decisions = df_decisions.tail(10)
        st.dataframe(recent_decisions[['timestamp', 'mlp_prob', 'ppo_action', 'decision', 'confidence']])
        
        # Decision distribution
        st.subheader("Decision Distribution")
        decision_counts = df_decisions['decision'].value_counts()
        fig_pie = px.pie(values=decision_counts.values, names=decision_counts.index, title="Decision Distribution")
        st.plotly_chart(fig_pie, use_container_width=True)
        
        # MLP probability over time
        st.subheader("MLP Probability Over Time")
        fig_line = px.line(df_decisions, x='timestamp', y='mlp_prob', 
                          title="MLP Probability Trend",
                          labels={'mlp_prob': 'MLP Probability', 'timestamp': 'Time'})
        fig_line.add_hline(y=0.5, line_dash="dash", line_color="red", annotation_text="Neutral")
        fig_line.add_hline(y=0.65, line_dash="dash", line_color="green", annotation_text="Buy Threshold")
        fig_line.add_hline(y=0.35, line_dash="dash", line_color="orange", annotation_text="Sell Threshold")
        st.plotly_chart(fig_line, use_container_width=True)
        
    else:
        st.warning("No decisions logged yet. Start the inference worker to see data.")

with col2:
    st.header("📈 Statistics")
    
    if os.path.exists(decisions_csv):
        df_decisions = pd.read_csv(decisions_csv)
        df_decisions['timestamp'] = pd.to_datetime(df_decisions['timestamp'])
        
        # Calculate statistics
        total_decisions = len(df_decisions)
        buy_decisions = len(df_decisions[df_decisions['decision'] == 'BUY'])
        sell_decisions = len(df_decisions[df_decisions['decision'] == 'SELL'])
        hold_decisions = len(df_decisions[df_decisions['decision'] == 'HOLD'])
        
        avg_confidence = df_decisions['confidence'].mean()
        avg_mlp_prob = df_decisions['mlp_prob'].mean()
        
        # Display metrics
        st.metric("Total Decisions", total_decisions)
        st.metric("Buy Signals", buy_decisions)
        st.metric("Sell Signals", sell_decisions)
        st.metric("Hold Signals", hold_decisions)
        st.metric("Avg Confidence", f"{avg_confidence:.3f}")
        st.metric("Avg MLP Probability", f"{avg_mlp_prob:.3f}")
        
        # Recent activity
        st.subheader("Recent Activity")
        last_decision = df_decisions.iloc[-1] if len(df_decisions) > 0 else None
        if last_decision is not None:
            st.write(f"**Last Decision:** {last_decision['decision']}")
            st.write(f"**MLP Prob:** {last_decision['mlp_prob']:.3f}")
            st.write(f"**PPO Action:** {last_decision['ppo_action']}")
            st.write(f"**Confidence:** {last_decision['confidence']:.3f}")
            st.write(f"**Time:** {last_decision['timestamp']}")

# System status
st.header("🔧 System Status")
col3, col4, col5 = st.columns(3)

with col3:
    # Check if models exist
    mlp_exists = os.path.exists('checkpoints/mlp_prod_checkpoint.pth')
    ppo_exists = os.path.exists('checkpoints/ppo_prod_policy.zip')
    
    st.subheader("Models")
    st.write(f"MLP Model: {'✅ Loaded' if mlp_exists else '❌ Not Found'}")
    st.write(f"PPO Policy: {'✅ Loaded' if ppo_exists else '❌ Not Found'}")

with col4:
    # Check data files
    data_exists = os.path.exists('data/TOY_1m.csv')
    log_exists = os.path.exists('data/trading.log')
    
    st.subheader("Data Files")
    st.write(f"Toy Data: {'✅ Available' if data_exists else '❌ Missing'}")
    st.write(f"Trading Log: {'✅ Active' if log_exists else '❌ Not Started'}")

with col5:
    # Environment status
    st.subheader("Environment")
    paper_mode = os.getenv('PAPER_MODE', 'true')
    st.write(f"Paper Mode: {'✅ Enabled' if paper_mode == 'true' else '❌ Disabled'}")
    st.write(f"Trade Symbol: {os.getenv('TRADE_SYMBOL', 'AAPL')}")
    
    # IBKR status
    try:
        from api.ibkr_client import ibkr_client
        ibkr_status = '✅ Connected' if ibkr_client.is_connected() else '❌ Not Connected'
        st.write(f"IBKR: {ibkr_status}")
    except:
        st.write("IBKR: ❌ Not Available")

# Footer
st.markdown("---")
st.markdown("*Dashboard updates automatically. Check the sidebar for refresh settings.*")
