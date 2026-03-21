import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go

# 1. Page Config
st.set_page_config(page_title="Woranat's AI Trading Hub", layout="wide")
st.title("AI Ensemble Trading Dashboard")
st.markdown("---")

# 2. Sidebar for Controls
st.sidebar.header("Settings")
ticker = st.sidebar.text_input("Stock Ticker", "SIRI").upper()
api_url = f"http://127.0.0.1:8000/predict/{ticker.lower()}"

# 3. Main Dashboard Logic
if st.sidebar.button("Run AI Analysis"):
    try:
        with st.spinner(f"Fetching predictions for {ticker}..."):
            response = requests.get(api_url)
            
            if response.status_code == 200:
                data = response.json()
                
                # --- ROW 1: Key Metrics ---
                col1, col2, col3 = st.columns(3)
                
                # Color code the signal
                signal_color = "green" if data['signal'] == "BUY" else "red" if data['signal'] == "SELL" else "gray"
                
                col1.metric("Final Signal", data['signal'], delta_color="normal")
                col2.metric("Ensemble Confidence", data['confidence'])
                col3.write(f"**Ticker:** {ticker}")

                st.markdown("---")

                # --- ROW 2: The Gemini Report ---
                st.subheader("Gemini AI Analyst Report")
                st.info(data['gemini_report'])

                # --- ROW 3: Probability Visualizer ---
                st.subheader("Model Vote Breakdown")
                probs = data['raw_probs']
                
                # Create a simple bar chart using Plotly
                fig = go.Figure(go.Bar(
                    x=list(probs.keys()),
                    y=list(probs.values()),
                    marker_color=['#636EFA', '#EF553B', '#00CC96']
                ))
                fig.update_layout(title="Probability of 'UP' Movement by Model", yaxis_range=[0,1])
                st.plotly_chart(fig, use_container_width=True)

            else:
                st.error(f"API Error: {response.json().get('detail', 'Unknown error')}")
    
    except Exception as e:
        st.error(f"Connection Failed: Is your FastAPI server (main.py) running? Error: {e}")

else:
    st.write("Enter a ticker and click 'Run AI Analysis' to start.")

# 4. Data Preview
st.sidebar.markdown("---")
if st.sidebar.checkbox("Show Raw Training Data"):
    try:
        df = pd.read_csv(f"data/{ticker.lower()}_training_ready.csv")
        st.subheader("Recent Historical Data")
        st.dataframe(df.tail(10))
    except:
        st.sidebar.warning("CSV data not found.")

st.markdown("---")
st.subheader("💬 Chat with your AI Trading Assistant")

# 1. Initialize Chat History in Session State
if "messages" not in st.session_state:
    st.session_state.messages = []

# 2. Display Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 3. Chat Input Logic
if prompt := st.chat_input("Ask me anything about the analysis..."):
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 4. Get Response from your FastAPI (or directly from Gemini)
    with st.chat_message("assistant"):
        try:
            # We send the whole history to Gemini so it has context
            # (Note: This uses your API key, so watch the quota!)
            response = requests.post("http://127.0.0.1:8000/chat", 
                                   json={"message": prompt, "history": st.session_state.messages})
            
            full_response = response.json()['reply']
            st.markdown(full_response)
            st.session_state.messages.append({"role": "assistant", "content": full_response})
        except:
            st.error("AI is still on its coffee break (Quota 429). Try again in a minute!")

