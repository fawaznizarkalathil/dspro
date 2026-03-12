import requests
s=requests.Session()
s.post('http://127.0.0.1:5000/login', data={'username':'admin','password':'password'})
for uid in [1150086,530559]:
    r=s.get(f'http://127.0.0.1:5000/api/user/{uid}/predict')
    print(uid, r.status_code, r.json())
