import os
import sys
import logging
import clustering
import pandas as pd
import questionnaire as qtn
from sklearn.cluster import KMeans
from argparse import ArgumentParser
import warnings

warnings.simplefilter(action='ignore', category=FutureWarning)

script_directory = os.path.dirname(os.path.abspath(__file__))
proyect_directory = os.path.join(script_directory, '..')
sys.path.append(proyect_directory)

def main():

    parser = ArgumentParser(description='Training model.')
    parser.add_argument('--frequency', default= '8', help='Frequency of the time session.')

    args = parser.parse_args()

    logging.basicConfig(format='%(filename)s: %(message)s', level=logging.DEBUG)
    logging.info('Started')

    preparing_data(**vars(args))

    logging.info('Finished')

def get_log(path='mdl_logstore_standard_log.csv'):
    log = pd.read_csv(path, low_memory=False)
    log['timecreated'] = pd.to_datetime(log['timecreated'], unit='s')
    log = log[~log["eventname"].str.contains("updated")]
    log = log.sort_values(by=['userid', 'timecreated'])
    return log

def get_resources(path='page_resources.csv'):
    return pd.read_csv(path, low_memory=False)

def preparing_data(**kwargs) -> None:
    freq = kwargs['frequency'] + ' H'
    logs = get_log('data/mdl_logstore_standard_log.csv')
    logs['time_diff'] = logs.groupby('userid')['timecreated'].diff()
    T = pd.Timedelta(freq)
    logs['session'] = (logs['time_diff'] >= T).cumsum() + 1
    logs.drop(['time_diff'], axis=1, inplace=True)

    filtered_resources_mod_page = clustering.process_mod_page(logs)
    grouped_mod_scorm = clustering.process_mod_scorm(logs)
    final_df = clustering.combine_logs(filtered_resources_mod_page, grouped_mod_scorm)

    page_resources = get_resources('data/page_resources.csv')
    page_resources = page_resources.drop(columns=['resource_ll'])
    scorm_resources = get_resources('data/scorm_resources.csv')
    scorm_resources = scorm_resources.drop(columns=['resource_ll'])
    questionnaire = qtn.get_questionnaire('data/ILS Questionnaire v13.csv', 'data/mdl_user.csv')
    # Merge user versions
    merged_df = clustering.merge_user_versions(final_df, questionnaire)

    # Assign specific versions
    merged_df = clustering.assign_versions(merged_df)

    # Merge with SCORM and Page resources
    merged_final = clustering.merge_resources(merged_df, scorm_resources, page_resources)
    # Convert specific columns to integer
    merged_final = clustering.convert_columns_to_int(merged_final, ['userid', 'session', 'objectid', 'duration', 'version'])

    # Update resource column
    merged_final = clustering.update_resource_column(merged_final)

    # Filter by learning styles
    learning_styles = clustering.filter_learning_styles(merged_final)

    kmeans = KMeans(6, init='k-means++', random_state=42, n_init='auto')

    # Clustering learning styles
    clustered_styles = clustering.process_learning_styles(learning_styles, kmeans, 'models/model.pkl')
    #final_result = clustering.merge_cluster_results(clustered_styles)
    #print(final_result)

if __name__ == '__main__':
    main()