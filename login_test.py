import requests
s = requests.Session()
print('initial', s.get('http://127.0.0.1:5000/').status_code)
resp = s.post('http://127.0.0.1:5000/login', data={'username':'admin','password':'password'}, allow_redirects=False)
print('post login', resp.status_code, resp.headers.get('Location'))
print('overview', s.get('http://127.0.0.1:5000/api/overview').status_code)
