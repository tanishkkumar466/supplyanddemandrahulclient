from binance import Client
import websocket
import time 


Client = websocket.Client("wss://stream.binance.com:9443/ws/btcusdt@trade")

getprice = Client.get_ticker('BTC/USDT')
print(getprice)

while fetch is None:
    fetch = getprice.fetch_ticker('BTC/USDT')

print(fetch)

print(fetch['last'])