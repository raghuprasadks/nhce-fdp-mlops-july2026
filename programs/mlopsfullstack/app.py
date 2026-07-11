from flask import Flask, request
app = Flask(__name__)
products = []
@app.route('/', methods=['GET'])
def welcome():
    return "Welcome to flask api"
@app.route('/hello')
def hello():
    return "Hello World"
@app.route('/addproduct', methods=['POST'])
def addproduct():
    # Handle the POST request for adding a product
    product = request.get_json()
    products.append(product)
    return "Product added"

@app.route('/listproducts')
def listProducts():
    return products

    
if (__name__ == '__main__'):
    app.run(debug=True)
