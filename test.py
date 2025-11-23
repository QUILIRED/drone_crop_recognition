import requests

# Probar el endpoint /process_image
url = 'http://localhost:5000/process_image'
files = {'image': open('processed_frame_001.png', 'rb')}
response = requests.post(url, files=files)
print('Status Code:', response.status_code)
print('Response:', response.json())