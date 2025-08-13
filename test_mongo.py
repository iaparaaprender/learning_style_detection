if __name__ == "__main__":
    from pymongo.errors import AutoReconnect
    import os
    import time
    from pymongo import MongoClient
    from dotenv import load_dotenv

    load_dotenv()
    mongo_uri = os.getenv("MONGO_URI")

    if not mongo_uri:
        raise ValueError("No MONGO_URI found in environment variables")

    def connect_to_mongo(mongo_uri, retries=5, delay=5):
        for attempt in range(retries):
            try:
                client = MongoClient(mongo_uri, connectTimeoutMS=30000, socketTimeoutMS=30000)
                db = client['learninglocker_v2']
                return db
            except AutoReconnect as e:
                print(f"Attempt {attempt + 1} failed: {e}. Retrying in {delay} seconds...")
                time.sleep(delay)
        raise Exception("Failed to connect to MongoDB after multiple retries.")

    # Connect and list collections
    try:
        db = connect_to_mongo(mongo_uri)
        print("Connected to MongoDB!")
        print("Collections in 'learninglocker_v2':")
        print(db.list_collection_names())
    except Exception as e:
        print("Connection test failed:", e)

