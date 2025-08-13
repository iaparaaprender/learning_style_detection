import pickle
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

course_filters = {
    "CONS-Razonamiento Lógico V12 (2024-1)": {
        "$or": [
            {"statement.object.definition.name.es": "CONS-Razonamiento Lógico V12 (2024-1)"},
            {"statement.context.contextActivities.grouping.definition.name.es": "CONS-Razonamiento Lógico V12 (2024-1)"}
        ]
    },
    "Razonamiento Lógico V13 con SCORM (2024-2)": {
        "$or": [
            {"statement.object.definition.name.es": "Razonamiento Lógico V13 con SCORM (2024-2)"},
            {"statement.context.contextActivities.grouping.definition.name.es": "Razonamiento Lógico V13 con SCORM (2024-2)"}
        ]
    },
    "Razonamiento Lógico V13 sin SCORM (2024-2)": {
        "$or": [
            {"statement.object.definition.name.es": "Razonamiento Lógico V13 sin SCORM (2024-2)"},
            {"statement.context.contextActivities.grouping.definition.name.es": "Razonamiento Lógico V13 sin SCORM (2024-2)"}
        ]
    },
    "Razonamiento Lógico V13 (2025-1)": {
        "$or": [
            {"statement.object.definition.name.es": "Razonamiento Lógico V13 (2025-1)"},
            {"statement.context.contextActivities.grouping.definition.name.es": "Razonamiento Lógico V13 (2025-1)"}
        ]
    },
}

def get_emails(db):
    personaIdentifiers_collection = db["personaIdentifiers"]
    personaIdentifiers_data = list(personaIdentifiers_collection.find({"ifi.key": "mbox"}))

    email_dict = {}
    for attribute in personaIdentifiers_data:
        persona_id = str(attribute["persona"])
        email = attribute["ifi"]["value"].replace("mailto:", "")
        email_dict[persona_id] = email
    return email_dict

def get_statements(db, days = 1):
    emails = get_emails(db)
    user = {key: value for key, value in emails.items()}

    today = datetime.now()
    T = today - timedelta(days=days)

    query = {
        **course_filters['Razonamiento Lógico V13 (2025-1)'],
        "timestamp": {"$gte": T}
    }

    projection = {
        "timestamp": 1,
        "statement.context.extensions": 1,
        "activities": 1,
        "person": 1
    }

    statements_collection = db['statements']
    statements_data = list(statements_collection.find(query, projection))
    statements_df = pd.DataFrame(statements_data)
    today = datetime.now().date()
    T = today - timedelta(days=days)
    statements_df = statements_df[(statements_df['timestamp'].dt.date >= T)]
    statements_df = statements_df[statements_df['person'].apply(lambda x: isinstance(x, dict) and '_id' in x)].copy()
    statements_df['person'] = statements_df['person'].apply(lambda x: str(x['_id']))

    df = statements_df[statements_df['person'].isin(user)].copy()
    df['email'] = df['person'].apply(lambda x: user[x])
    df['timecreated'] = df['timestamp']
    df['eventname'] = df['statement'].apply(lambda x: x.get('context').get('extensions').get('http://lrs&46;learninglocker&46;net/define/extensions/info').get('event_name'))
    df['objectid'] = df['activities'].apply(lambda x: int(x[0].split('=')[-1]))
    df = df[~df["eventname"].str.contains("updated")]
    df = df.sort_values(by=['email', 'timecreated'])
    return df

def duration(row):
    """
    Calculate duration for each row by finding the difference between
    timestamps and shift it by one. Filter out the last row and return.
    """
    row['duration'] = (row['timecreated'].diff().dt.total_seconds()).round(2).shift(-1)
    row = row[:-1]
    return row

def process_mod_page(df):
    """
    Process statements related to 'mod_page' events and calculate duration.
    """
    logs_mod_page = df.groupby('email').apply(duration)[['eventname', 'objectid', 'timecreated', 'duration']]
    filtered_resources_mod_page = logs_mod_page[logs_mod_page['eventname'].isin([r'\mod_page\event\course_module_viewed'])]
    filtered_resources_mod_page = filtered_resources_mod_page[['eventname', 'objectid', 'duration']].reset_index()[['email', 'eventname', 'objectid', 'duration']]
    return filtered_resources_mod_page

def process_mod_scorm(df):
    """
    Process statements related to 'mod_scorm' events and calculate duration.
    """
    logs_mod_scorm = df.groupby('email').apply(duration)[['eventname', 'objectid', 'timecreated', 'duration']]
    logs_mod_scorm = logs_mod_scorm[['eventname', 'objectid', 'duration']].reset_index()[['email', 'eventname', 'objectid', 'duration']]
    logs_mod_scorm = logs_mod_scorm[logs_mod_scorm['eventname'].str.contains('scorm')]
    mask = logs_mod_scorm['eventname'] == "\\mod_scorm\\event\\course_module_viewed"
    logs_mod_scorm['objectid'] = logs_mod_scorm.groupby(mask.cumsum())['objectid'].transform('first')
    logs_mod_scorm.loc[:, "eventname"] = logs_mod_scorm["eventname"].str.replace(r'\\mod_scorm\\event\\[a-zA-Z_]+', 'mod_scorm', regex=True)
    logs_mod_scorm['group'] = (logs_mod_scorm['objectid'] != logs_mod_scorm['objectid'].shift()).cumsum()

    logs_mod_scorm = logs_mod_scorm[['email', 'eventname', 'objectid', 'duration', 'group']].groupby('group').agg(
            email=('email', 'first'),
            eventname=('eventname', 'first'),
            objectid=('objectid', 'first'),
            duration=('duration', lambda x: x.sum())
        ).reset_index()

    return logs_mod_scorm[['email', 'eventname', 'objectid', 'duration']]

def get_resources(path='page_resources.csv'):
    return pd.read_csv(path, low_memory=False)

def merge_user_versions(df, learning_style):
    """
    Merges the final dataframe with learning style data to get user versions.
    """
    return df.merge(learning_style[['email', 'version']], on='email', how='left').fillna(1.0)

def filter_by_duration(df, min_duration=30, max_duration=3600):
    """
    Filter the dataframe based on the duration being between min_duration and max_duration.
    """
    return df[(df['duration'] >= min_duration) & (df['duration'] <= max_duration)]

def combine_logs(mod_page_df, mod_scorm_df):
    """
    Combine both mod_page and mod_scorm dataframes and filter by duration.
    """
    combined_logs = pd.concat([mod_page_df, mod_scorm_df])
    return filter_by_duration(combined_logs)

def merge_resources(merged_df, scorm_resources, page_resources):
    """
    Merges SCORM and Page resources with the main DataFrame.
    """
    page_resources = page_resources.drop_duplicates(subset=['resource'])

    merged_scorm = merged_df[merged_df['eventname'] == 'mod_scorm'].merge(
        scorm_resources, left_on=['objectid', 'version'], right_on=['resource', 'version'], how='left'
    ).dropna()

    merged_page = merged_df[merged_df['eventname'] == r'\mod_page\event\course_module_viewed'].merge(
        page_resources[['resource', 'input', 'perception', 'processing', 'understanding']],
        left_on=['objectid'], right_on=['resource'], how='left'
    ).dropna()
    return pd.concat([merged_page, merged_scorm], ignore_index=True).drop_duplicates()

def update_resource_column(df):
    """
    Updates the resource column based on event type.
    """
    df['resource'] = df.apply(
        lambda row: str(row['resource']) + 'S' if row['eventname'] == 'mod_scorm' 
        else str(row['resource']) + 'P' if row['eventname'] == r'\mod_page\event\course_module_viewed' 
        else str(row['resource']), axis=1
    )
    return df

def filter_learning_styles(df):
    """
    Filters data based on perception, input, processing, and understanding.
    """
    return {
        "sensing": df[df['perception'] <= -1][['email', 'resource', 'duration', 'perception']],
        "intuitive": df[df['perception'] >= 1][['email', 'resource', 'duration', 'perception']],
        "visual": df[df['input'] <= -1][['email', 'resource', 'duration', 'input']],
        "verbal": df[df['input'] >= 1][['email', 'resource', 'duration', 'input']],
        "active": df[df['processing'] <= -1][['email', 'resource', 'duration', 'processing']],
        "reflective": df[df['processing'] >= 1][['email', 'resource', 'duration', 'processing']],
        "sequential": df[df['understanding'] <= -1][['email', 'resource', 'duration', 'understanding']],
        "global": df[df['understanding'] >= 1][['email', 'resource', 'duration', 'understanding']]
    }

def weighting_style(style, pole, all_emails):
    if style.empty:
        return pd.DataFrame({'email': sorted(all_emails), 'mean_resource_access_weighted': 0, 'mean_time_per_resource_weighted': 0})

    # 🔹 Step 1: Compute resource counts
    resource_counts = style.groupby(['email', 'resource', pole]).size().reset_index(name='Count')
    resource_counts['Weight'] = resource_counts[pole].abs()
    resource_counts['Weighted_Access'] = resource_counts['Count'] * resource_counts['Weight']

    mean_access_per_resource = (
        resource_counts
        .groupby('email')
        .apply(lambda group: pd.Series({
            'mean_resource_access_weighted': (
                (group['Count'] * group['Weight']).sum() / group['Weight'].sum()
            ) if group['Weight'].sum() != 0 else 0
        }))
        .reset_index()
    )

    # 🔹 Step 2: Compute resource time
    if 'duration' in style.columns:
        resource_time = style.groupby(['email', 'resource']).mean(numeric_only=True).reset_index()
        resource_time['Weight'] = resource_time[pole].abs()
        resource_time['Weighted_Time'] = resource_time['duration'] * resource_time['Weight']

        mean_time_per_student = (
            resource_time.groupby('email')
            .apply(lambda group: pd.Series({
                'mean_time_per_resource_weighted': (
                    (group['duration'] * group['Weight']).sum() / group['Weight'].sum()
                ) if group['Weight'].sum() != 0 else 0
            }))
            .reset_index()
        )
    else:
        mean_time_per_student = pd.DataFrame({'email': all_emails, 'mean_time_per_resource_weighted': 0})

    # 🔹 Step 3: Ensure all emails are included
    mean_access_per_resource = mean_access_per_resource.set_index('email').reindex(all_emails, fill_value=0).reset_index()
    mean_time_per_student = mean_time_per_student.set_index('email').reindex(all_emails, fill_value=0).reset_index()

    # 🔹 Step 4: Merge results
    result = pd.merge(mean_access_per_resource, mean_time_per_student, on='email', how='outer').fillna(0)

    return result

def compute_weighted_styles(learning_styles):
    """
    Computes weighted access and time for different learning styles.
    
    Parameters:
    - learning_styles (dict): Dictionary with learning styles as keys and corresponding dataframes as values.

    Returns:
    - dict: A dictionary where keys are learning style names and values are their respective weighted dataframes.
    """
    style_poles = {
        'sensing': 'perception',
        'intuitive': 'perception',
        'visual': 'input',
        'verbal': 'input',
        'active': 'processing',
        'reflective': 'processing',
        'sequential': 'understanding',
        'global': 'understanding'
    }

    # 🔹 Extract all unique emails from learning_styles
    all_emails = sorted(set().union(*(df['email'].unique() for df in learning_styles.values())))

    return {
        style: weighting_style(learning_styles[style], pole, all_emails)
        for style, pole in style_poles.items()
        if style in learning_styles
    }

def predict_learning_styles(new_data: dict, name_pkl: str) -> dict:
    """
    Loads the trained KMeans models and applies clustering to new data.

    Parameters:
    - new_data (dict): Dictionary with learning styles as keys and corresponding new dataframes as values.
    - name_pkl (str): Path to the saved pickle file containing trained models.

    Returns:
    - dict: Dictionary with clustered new data for each learning style.
    """
    with open(name_pkl, "rb") as f:
        models_dict = pickle.load(f)

    clustered_new_data = {}

    for style in new_data:
        if style in models_dict:
            model_info = models_dict[style]
            model = model_info["model"]
            label_map = model_info["label_map"]

            df = new_data[style].copy()
            df['cluster'] = model.predict(df[['mean_resource_access_weighted', 'mean_time_per_resource_weighted']])

            df['cluster'] = df['cluster'].map(label_map)

            clustered_new_data[style] = df
        else:
            print(f"Warning: No trained model found for {style}")

    return clustered_new_data

def merge_cluster_results(clustered_styles):
    """
    Merges clustered results into four main categories: perception, input, processing, and understanding.

    Parameters:
    - clustered_styles (dict): Dictionary with clustered dataframes.

    Returns:
    - pd.DataFrame: Final DataFrame with categorized clusters.
    """
    categories = {
        'input': ['visual', 'verbal'],
        'perception': ['sensing', 'intuitive'],
        'processing': ['active', 'reflective'],
        'understanding': ['sequential', 'global']
    }

    result = pd.DataFrame()
    
    for category, clusters in categories.items():
        merged = None
        
        for cluster in clusters:
            df = clustered_styles[cluster]
            df = df.rename(columns={'cluster': cluster})
            if merged is None:
                merged = df[['email', cluster, 'mean_resource_access_weighted', 'mean_time_per_resource_weighted']]
            else:
                merged = pd.merge(
                    merged,
                    df[['email', cluster, 'mean_resource_access_weighted', 'mean_time_per_resource_weighted']],
                    on=['email'],
                    how='outer'
                )

        merged = merged.fillna(0)
        merged[category] = merged[clusters].sum(axis=1)

        def tie_breaker(row):
            if row[category] % 2 == 0:
                norm1 = np.sqrt(row['mean_resource_access_weighted_x']**2 + row['mean_time_per_resource_weighted_x']**2)
                norm2 = np.sqrt(row['mean_resource_access_weighted_y']**2 + row['mean_time_per_resource_weighted_y']**2)

                if norm1 > norm2:
                    return row[category] - 1
                elif norm2 > norm1:
                    return row[category] + 1
            return row[category]

        merged[category] = merged.apply(tie_breaker, axis=1)
        
        if result.empty:
            result = merged[['email', category]]
        else:
            result = pd.merge(result, merged[['email', category]], on=['email'], how='outer')

    return result.fillna(0).astype({'perception': int, 'input': int, 'processing': int, 'understanding': int})

def save_to_mongodb(data_to_insert, learning_style_collection):
    for record in data_to_insert:
        query = {"email": record["email"]}
        timestamp = datetime.utcnow()

        record["timestamp"] = timestamp

        update = {
            "$set": {
                "version": record["version"],
                "perception": record["perception"],
                "input": record["input"],
                "processing": record["processing"],
                "understanding": record["understanding"],
                "timestamp": timestamp
            },
            "$push": {
                "history": {
                    "version": record["version"],
                    "perception": record["perception"],
                    "input": record["input"],
                    "processing": record["processing"],
                    "understanding": record["understanding"],
                    "timestamp": timestamp
                }
            }
        }

        learning_style_collection.update_one(query, update, upsert=True)

def assign_version(row):
    if row['perception'] < 0 and row['input'] < 0:
        return 1
    elif row['perception'] < 0 and row['input'] > 0:
        return 2
    elif row['perception'] > 0 and row['input'] < 0:
        return 3
    elif row['perception'] > 0 and row['input'] > 0:
        return 4
