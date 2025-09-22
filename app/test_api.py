import requests

url = "http://127.0.0.1:5000/predict"
data = {"text": "Looking forward to the demo!"}

response = requests.post(url, json=data)
print(response.json())
