import os
import sys
import pandas as pd
from random import choice
from dotenv import load_dotenv
from pymongo import MongoClient
from argparse import ArgumentParser
from flask import Flask, request, jsonify
from flasgger import Swagger

load_dotenv()
mongo_uri = os.getenv("MONGO_URI")

if not mongo_uri:
    raise ValueError("No MONGO_URI found in environment variables")

client = MongoClient(mongo_uri)
db = client['learninglocker_v2']
learning_style_collection = db['learningStyle']

app = Flask(__name__)
swagger = Swagger(app)

def undertermined_learning_style(email):
    learning_style = {
                      'user' : email,
                      'perception' : -1,
                      'input' : -1,
                      'processing' : -1,
                      'understanding': -3,
                     }
    return learning_style

def main():
    parser = ArgumentParser(description='Simple Flask web service for learning style detection.')
    parser.add_argument('--port', default=5000, help='Port of web service.')
    #parser.add_argument('--cert', help='Path to SSL certificate file', default='path/to/cert.pem')
    #parser.add_argument('--key', help='Path to SSL key file', default='path/to/key.pem')

    args = parser.parse_args()
    #app.run(host='0.0.0.0', port=args.port, ssl_context=(args.cert, args.key))
    app.run(host='0.0.0.0', port=args.port)

@app.route('/learning_style', methods=['POST'])
def get_data():
    """
    Get Learning Style
    ---
    parameters:
      - name: email
        in: formData
        type: string
        required: true
        description: The user's email address
    responses:
      200:
        description: The user's learning style
        schema:
          id: learning_style
          properties:
            user:
              type: string
              description: The user's email
            perception:
              type: integer
              description: Perception value
            input:
              type: integer
              description: Input value
            processing:
              type: integer
              description: Processing value
            understanding:
              type: integer
              description: Understanding value
      400:
        description: Email is missing
      500:
        description: Internal Server Error
    """
    try:
        email = request.form.get('email')
        if not email:
            return jsonify({'error': 'Email is missing'}), 400
        result = learning_style_collection.find_one({"email": email})
        if result:
            learning_style = {
                'user': result['email'],
                'perception': result['perception'],
                'input': result['input'],
                'processing': result['processing'],
                'understanding': result['understanding'],
            }
        else:
            learning_style = undertermined_learning_style(email)
        return jsonify(learning_style), 200

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
   main()