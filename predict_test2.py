import requests
s=requests.Session()
# login
s.post('http://127.0.0.1:5000/login', data={'username':'admin','password':'password'})
for uid in [1879, 1, 12345]:
    r = s.get(f'http://127.0.0.1:5000/api/user/{uid}/predict')
    print(uid, r.status_code, r.json())
