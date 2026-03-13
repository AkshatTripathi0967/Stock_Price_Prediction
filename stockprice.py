import yfinance as yf
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt
import streamlit as st
st.set_page_config(page_title="Stock Price Prediction", page_icon="📈")
st.title("📈Stock Price Prediction📈")
st.markdown("This application predicts the stock price of a company using historical data and machine learning. The model is trained on the past 5 years of stock data and makes predictions based on the latest 30 days of data. The predicted price is for the next trading day.")
with st.sidebar:
    st.header("⚙️ Settings")
    input_stock = st.text_input("Enter Stock Ticker", "AAPL")
if input_stock:
    st.subheader(f"📊 Analyzing Stock: {input_stock}")
    def main():
       df  = yf.download(f"{input_stock}",period="5y",interval="1d")
       df["MA_5"]=df["Close"].rolling(window=5).mean()
       df["MA_10"]=df["Close"].rolling(window=10).mean()
       df["MA_20"]=df["Close"].rolling(window=20).mean()
       df["volatility"]=df["Close"].rolling(10).std()
       df["return"]=df["Close"].pct_change()
       df["Target"]=df["Close"].shift(-1)
       df.dropna(inplace=True)
       return df
    df = main()
    def modelfitting():   
       X = df[["MA_5","MA_10","MA_20","volatility","return"]]
       y = df["Target"]
       model = RandomForestRegressor(n_estimators=300,random_state=42,max_depth=10)
       model.fit(X,y)
       return model
    model = modelfitting()
    def extraction():
        latest = yf.download(f"{input_stock}",period="30d",interval="1d")
        latest["MA_5"]=latest["Close"].rolling(window=5).mean()
        latest["MA_10"]=latest["Close"].rolling(window=10).mean()
        latest["MA_20"]=latest["Close"].rolling(window=20).mean()
        latest["volatility"]=latest["Close"].rolling(10).std()
        latest["return"]=latest["Close"].pct_change()
        latest["Target"]=latest["Close"].shift(-1)
        latest.dropna(inplace=True)
        X_latest = latest[["MA_5","MA_10","MA_20","volatility","return"]].tail(1)
        predictions = model.predict(X_latest)
        return predictions,latest
    predictions,latest = extraction()
    st.divider()
    def visualization():
       fig, ax = plt.subplots()
       figure, axi = plt.subplots(figsize=(15, 10))
       ax.plot(df.index, df["Close"], label="Historical trend of NVDA Price")
       axi.plot(latest.index, latest["Close"], label="Actual Price")
       return figure,fig
    figure,fig = visualization()
    col4, col5 = st.columns(2)
    with col4:
        st.subheader("📉 5-Year Historical Trend")
        st.pyplot(fig)
    with col5:
        st.subheader("📊 Last 30 Days Trend")
        st.pyplot(figure)
    st.divider()
    st.warning("The predicted price is for the next trading day. If you are predicting the stock price during the day time then you will get the Close price of that day as the predicted price. If you are predicting the stock price after the market closes then you will get the predicted price for the next day.")
    if st.button("🔮 Predict Price", use_container_width=True):
         st.success(f"Predicted Price of the Stock is : ${predictions[0]:.2f}")
    st.divider()
    if st.button("Market Overview"):
        st.header("📌  Current Market Overview")
        col1, col2, col3 = st.columns(3)

        with col1:
            price = float(latest['Close'].iloc[-1])
            st.metric("Latest Price", f"${price:.2f}")

        with col2:
            st.metric("Predicted Price", f"${predictions[0]:.2f}")

        


