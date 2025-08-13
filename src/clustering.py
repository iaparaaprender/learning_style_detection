import pickle
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

def duration(row):
    """
    Calculate duration for each row by finding the difference between
    timestamps and shift it by one. Filter out the last row and return.
    """
    row['duration'] = (row['timecreated'].diff().dt.total_seconds()).round(2).shift(-1)
    row = row[:-1]  # Remove the last row since it has no 'next' timestamp to calculate duration.
    return row

def process_mod_page(df):
    """
    Process logs related to 'mod_page' events and calculate duration.
    """
    logs_mod_page = df.groupby('userid').apply(duration)[['session', 'eventname', 'objectid', 'timecreated', 'duration']]
    filtered_resources_mod_page = logs_mod_page[logs_mod_page['eventname'].isin([r'\mod_page\event\course_module_viewed'])]
    filtered_resources_mod_page = filtered_resources_mod_page[['session', 'eventname', 'objectid', 'duration']].reset_index()[['userid', 'session', 'eventname', 'objectid', 'duration']]
    return filtered_resources_mod_page

def process_mod_scorm(df):
    """
    Process logs related to 'mod_scorm' events and calculate duration.
    """
    logs_mod_scorm = df.groupby('userid').apply(duration)[['session', 'eventname', 'objectid', 'timecreated', 'duration']]
    logs_mod_scorm = logs_mod_scorm[['session', 'eventname', 'objectid', 'duration']].reset_index()[['userid', 'session', 'eventname', 'objectid', 'duration']]
    logs_mod_scorm = logs_mod_scorm[logs_mod_scorm['eventname'].str.contains('scorm')]
    mask = logs_mod_scorm['eventname'] == "\\mod_scorm\\event\\course_module_viewed"
    logs_mod_scorm['objectid'] = logs_mod_scorm.groupby(mask.cumsum())['objectid'].transform('first')
    logs_mod_scorm.loc[:, "eventname"] = logs_mod_scorm["eventname"].str.replace(r'\\mod_scorm\\event\\[a-zA-Z_]+', 'mod_scorm', regex=True)
    logs_mod_scorm['group'] = (logs_mod_scorm['objectid'] != logs_mod_scorm['objectid'].shift()).cumsum()

    logs_mod_scorm = logs_mod_scorm[['userid', 'session', 'eventname', 'objectid', 'duration', 'group']].groupby('group').agg(
            userid=('userid', 'first'),
            session=('session', 'first'),
            eventname=('eventname', 'first'),
            objectid=('objectid', 'first'),
            duration=('duration', lambda x: x.sum())
        ).reset_index()

    return logs_mod_scorm[['userid', 'session', 'eventname', 'objectid', 'duration']]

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

def create_dataframe(resource_dict):
    """
    Converts a dictionary into a pandas DataFrame.
    """
    return pd.DataFrame(resource_dict)

def concatenate_versions(*dfs):
    """
    Concatenates multiple DataFrames.
    """
    return pd.concat(dfs, ignore_index=True)

def merge_user_versions(final_df, questionnaire):
    """
    Merges the final dataframe with questionnaire data to get user versions.
    """
    return final_df.merge(questionnaire[['userid', 'version']], on='userid', how='left').fillna(1.0)

def assign_versions(merged_df):
    """
    Assigns version 1 to even object IDs for 'mod_scorm' events.
    """
    merged_df.loc[(merged_df['eventname'] == 'mod_scorm') & (merged_df['objectid'] % 2 == 0), 'version'] = 1
    return merged_df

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

def convert_columns_to_int(df, columns):
    """
    Converts specified columns to integer type.
    """
    df[columns] = df[columns].astype(int)
    return df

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
        "sensing": df[df['perception'] <= -1][['userid', 'session', 'resource', 'duration', 'perception']],
        "intuitive": df[df['perception'] >= 1][['userid', 'session', 'resource', 'duration', 'perception']],
        "visual": df[df['input'] <= -1][['userid', 'session', 'resource', 'duration', 'input']],
        "verbal": df[df['input'] >= 1][['userid', 'session', 'resource', 'duration', 'input']],
        "active": df[df['processing'] <= -1][['userid', 'session', 'resource', 'duration', 'processing']],
        "reflective": df[df['processing'] >= 1][['userid', 'session', 'resource', 'duration', 'processing']],
        "sequential": df[df['understanding'] <= -1][['userid', 'session', 'resource', 'duration', 'understanding']],
        "global": df[df['understanding'] >= 1][['userid', 'session', 'resource', 'duration', 'understanding']]
    }

def weighting_style(style, pole):
    # Count resource accesses grouped by userid, session, resource, and pole
    resource_counts = style.groupby(['userid', 'session', 'resource', pole]).size().reset_index(name='Count')
    resource_counts['Weight'] = resource_counts[pole].abs()
    resource_counts['Weighted_Access'] = resource_counts['Count'] * resource_counts['Weight']

    # Calculate weighted mean access per resource, grouped by userid and session
    mean_access_per_resource = (
        resource_counts
        .groupby(['userid', 'session'])
        .apply(lambda group: pd.Series({
            'mean_resource_access_weighted': (
                (group['Count'] * group['Weight']).sum() / group['Weight'].sum()
            )
        }))
        .reset_index()
    )

    # Calculate resource time and weights
    resource_time = style.groupby(['userid', 'session', 'resource']).mean().reset_index()
    resource_time['Weight'] = resource_time[pole].abs()
    resource_time['Weighted_Time'] = resource_time['duration'] * resource_time['Weight']

    # Calculate weighted mean time per resource, grouped by userid and session
    mean_time_per_student = (
        resource_time.groupby(['userid', 'session'])
        .apply(lambda group: pd.Series({
            'mean_time_per_resource_weighted': (
                (group['duration'] * group['Weight']).sum() / group['Weight'].sum()
            )
        }))
        .reset_index()
    )

    # Combine the results for access and time metrics
    result = pd.merge(mean_access_per_resource, mean_time_per_student, on=['userid', 'session'])
    return result

def compute_weighted_styles(learning_styles):
    """
    Computes weighted access and time for different learning styles.
    
    Parameters:
    - learning_styles (dict): Dictionary with learning styles as keys and corresponding dataframes as values.

    Returns:
    - dict: A dictionary where keys are learning style names and values are their respective weighted dataframes.
    """
    # Define mapping of learning styles to their corresponding pole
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

    # Apply the weighting function dynamically
    return {
        style: weighting_style(learning_styles[style], pole)
        for style, pole in style_poles.items()
        if style in learning_styles  # Ensure the style exists in the input dictionary
    }

def clustering(df:pd.DataFrame, kmeans: KMeans, positive = True) -> pd.DataFrame:
    df = df.copy()
    kmeans.fit(df[['mean_resource_access_weighted', 'mean_time_per_resource_weighted']])
    labels = kmeans.labels_
    centroids = kmeans.cluster_centers_
    centroid_norms = np.linalg.norm(centroids, axis=1)

    sorted_indices = np.argsort(centroid_norms)[::-1] if not positive else np.argsort(centroid_norms)
    
    if positive: 
        new_labels_range = np.arange(1, 12, 2)  # 1, 3, 5, 7, 9, 11
    else:
        new_labels_range = np.arange(-11, 0, 2)  # -11, -9, -7, -5, -3, -1
    
    new_labels = np.zeros_like(labels)
    label_mapping = {}
    
    for new_label, old_label in enumerate(sorted_indices):
        new_labels[labels == old_label] = new_labels_range[new_label]
        label_mapping[int(old_label)] = int(new_labels_range[new_label])
    
    df['cluster'] = new_labels
    return df, kmeans, label_mapping

def process_learning_styles(learning_styles, kmeans, name_pkl):
    """
    Computes weighted features and applies clustering for each learning style.

    Parameters:
    - learning_styles (dict): Dictionary with learning styles as keys and corresponding dataframes as values.
    - kmeans (KMeans): Predefined KMeans model.

    Returns:
    - dict: Dictionary of clustered dataframes for each learning style.
    """
    weighted_styles = compute_weighted_styles(learning_styles)

    clustering_config = {
        'sensing': False, 'intuitive': True, 'visual': False, 'verbal': True,
        'active': False, 'reflective': True, 'sequential': False, 'global': True
    }

    models_dict = {}

    for style in weighted_styles:
        clustered_df, model, label_map = clustering(weighted_styles[style], kmeans, clustering_config[style])
        models_dict[style] = {
            "clustered_df": clustered_df,
            "model": model,
            "label_map": label_map
        }

    with open(name_pkl, "wb") as f:
        pickle.dump(models_dict, f)
    return models_dict


def merge_cluster_results(clustered_styles):
    """
    Merges clustered results into four main categories: perception, input, processing, and understanding.

    Parameters:
    - clustered_styles (dict): Dictionary with clustered dataframes.

    Returns:
    - pd.DataFrame: Final DataFrame with categorized clusters.
    """
    categories = {
        'perception': ['sensing', 'intuitive'],
        'input': ['visual', 'verbal'],
        'processing': ['active', 'reflective'],
        'understanding': ['sequential', 'global']
    }

    result = pd.DataFrame()
    
    for category, clusters in categories.items():
        merged = None
        
        for cluster in clusters:
            df = clustered_styles[cluster]["clustered_df"]
            df = df.rename(columns={'cluster': cluster})
            if merged is None:
                merged = df[['userid', 'session', cluster, 'mean_resource_access_weighted', 'mean_time_per_resource_weighted']]
            else:
                merged = pd.merge(
                    merged,
                    df[['userid', 'session', cluster, 'mean_resource_access_weighted', 'mean_time_per_resource_weighted']],
                    on=['session', 'userid'],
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
            result = merged[['userid', 'session', category]]
        else:
            result = pd.merge(result, merged[['userid', 'session', category]], on=['session', 'userid'], how='outer')

    return result.fillna(0).astype({'userid': int, 'session': int, 'perception': int, 'input': int, 'processing': int, 'understanding': int})