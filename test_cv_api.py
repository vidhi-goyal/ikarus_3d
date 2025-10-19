import requests

url = "http://127.0.0.1:8000/api/cv/predict_from_file"
file_path = r"data\image_cache\0040f8ad3ecd9245adf3a75ebe2db30654a20a72.jpg"

with open(file_path, "rb") as f:
    files = {"file": f}
    resp = requests.post(url, files=files)

print("Status:", resp.status_code)
print("Response:", resp.text)
