import yfinance as yf
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt
import streamlit as st
st.set_page_config(page_title="Stock Price Prediction", page_icon="📈")
st.title("📈Stock Price Prediction📈")
st.info("This application predicts the stock price of a company using historical data and machine learning. The model is trained on the past 5 years of stock data and makes predictions based on the latest 30 days of data. The predicted price is for the next trading day.")
input_stock = st.text_input("Enter the stock ticker symbol (e.g., AAPL for Apple Inc.):")
if input_stock:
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
    def visualization():
       fig, ax = plt.subplots()
       figure, axi = plt.subplots(figsize=(15, 10))
       ax.plot(df.index, df["Close"], label="Historical trend of NVDA Price")
       axi.plot(latest.index, latest["Close"], label="Actual Price")
       return figure,fig
    figure,fig = visualization()
    st.subheader(f"Historical Trend of {input_stock} Price for 5 years")
    st.pyplot(fig)
    st.subheader(f"Latest Trend of {input_stock} Price for 30 days")
    st.pyplot(figure)
    st.warning("The predicted price is for the next trading day. If you are predicting the stock price during the day time then you will get the Close price of that day as the predicted price. If you are predicting the stock price after the market closes then you will get the predicted price for the next day.")
    if st.button("Predict Stock Price"):
         st.write("The predicted price of the stock is:")
         st.write(f"${predictions[0]:.2f}")
     


