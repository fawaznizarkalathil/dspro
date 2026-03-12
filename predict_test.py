import requests
s=requests.Session()
# login
s.post('http://127.0.0.1:5000/login', data={'username':'admin','password':'password'})
resp=s.get('http://127.0.0.1:5000/api/user/1/predict')
print(resp.status_code, resp.json())
