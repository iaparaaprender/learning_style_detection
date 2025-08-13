import os
import time
import pandas as pd
import learning_locker as ll
from dotenv import load_dotenv
from pymongo import MongoClient
from argparse import ArgumentParser
from pymongo.errors import AutoReconnect

os.chdir(os.path.dirname(os.path.dirname(__file__)))  # Move up one level to project root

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

db = connect_to_mongo(mongo_uri)
learning_style_collection = db["learningStyle"]

def main():

    parser = ArgumentParser(description='Training model.')
    parser.add_argument('--days', default= 1, help='Last N days of logs.', type=int)

    args = parser.parse_args()
    print('Starting')
    predicting_data(**vars(args))
    print('finish')

def predicting_data(**kwargs) -> None:
    days = kwargs['days']

    print("Getting statements...")
    statements = ll.get_statements(db, days)

    print("Processing mod_page...")
    filtered_resources_mod_page = ll.process_mod_page(statements)
    grouped_mod_scorm = ll.process_mod_scorm(statements)
    final_df = ll.combine_logs(filtered_resources_mod_page, grouped_mod_scorm)

    if not final_df.empty:
        emails_to_filter = list(final_df['email'].unique())

        learning_style = pd.DataFrame(list(
            learning_style_collection.find({"email": {"$in": emails_to_filter}}, {"_id": 0})
        ))

        default_learning_style = {'perception': -1, 'input': -1, 'processing': -1, 'understanding': -3, 'version': 4}
        print(emails_to_filter)
        for email in emails_to_filter:
            if email not in learning_style["email"].values:
                missing_entry = default_learning_style.copy()
                missing_entry["email"] = email
                learning_style = pd.concat([learning_style, pd.DataFrame([missing_entry])], ignore_index=True)

        learning_style = learning_style[['email', 'input', 'perception', 'processing', 'understanding', 'version']]
        page_resources = ll.get_resources('data/page_resources.csv')
        page_resources = page_resources.drop(columns=['resource']).rename(columns={'resource_ll': 'resource'})
        scorm_resources = ll.get_resources('data/scorm_resources.csv')
        scorm_resources = scorm_resources.drop(columns=['resource']).rename(columns={'resource_ll': 'resource'})

        merged_df = ll.merge_user_versions(final_df, learning_style)
        merged_final = ll.merge_resources(merged_df, scorm_resources, page_resources)
        merged_final = ll.update_resource_column(merged_final)

        learning_styles = ll.filter_learning_styles(merged_final)

        weighted_styles = ll.compute_weighted_styles(learning_styles)

        predicted_styles = ll.predict_learning_styles(weighted_styles, 'models/model.pkl')
        final_result = ll.merge_cluster_results(predicted_styles)

        print(final_result)
        final_result['version'] = final_result.apply(ll.assign_version, axis=1)

        ll.save_to_mongodb(final_result.to_dict(orient="records"), learning_style_collection)

        print(final_result)

if __name__ == '__main__':
    main()
