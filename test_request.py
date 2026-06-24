import requests

url = "http://127.0.0.1:5000/predict"

#test 1 

possitive_test = {
    "text": "this app is amazing and very useful"
}

response = requests.post(url,json=possitive_test)
                         
print("Status Code:")
print(response.status_code)

print("\nResponse:")
print(response.json())


#test 2 

negative_test = {
    "text": "This product is terrible and disappointing"
}

response = requests.post(url,json=negative_test)

print("Status Code:")
print(response.status_code)

print("\nResponse:")
print(response.json())

# test 3

bad_test = {
    "message": "This product is terrible and disappointing"
}

response = requests.post(url,json=bad_test)

print("Status Code:")
print(response.status_code)

print("\nResponse:")
print(response.json())

