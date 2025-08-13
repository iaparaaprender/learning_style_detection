import json
import pandas as pd

def parse_json(json_str):
    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        return {}
    
def extract_affinity_values(affinity_dict):
    return affinity_dict['processing'], affinity_dict['understanding'], \
           affinity_dict['perception'], affinity_dict['input'],

def extract_type_view_count(views):
    count_view = {'udea':0, 'fys':0, 'fsi':0}
    for view in views:
        view = view['view']
        if view in count_view:
            count_view[view] += 1
    return count_view

def assign_version(row):
    if row['Perception'] < 0 and row['Input'] < 0:
        return 1
    elif row['Perception'] < 0 and row['Input'] > 0:
        return 2
    elif row['Perception'] > 0 and row['Input'] < 0:
        return 3
    elif row['Perception'] > 0 and row['Input'] > 0:
        return 4

def get_questionnaire(path_qtn='ILS Questionnaire v13.csv', path_users='mdl_user.csv'):
    df = pd.read_csv(path_qtn, low_memory=False)
    df[['Processing', 'Understanding', 'Perception', 'Input']] = df['Datos'].apply(parse_json).apply(lambda x: pd.Series(extract_affinity_values(x['affinity'])))
    df[['udea', 'fys', 'fsi']] = df['Datos'].apply(parse_json).apply(lambda x: pd.Series(extract_type_view_count(x['answers'])))

    questionnaire = df[['ID de usuario', 'Processing', 'Understanding', 'Perception', 'Input']]
    questionnaire = questionnaire.rename(columns={'ID de usuario': 'id'})

    user = pd.read_csv(path_users, low_memory=False)
    user = user.dropna(subset=['idnumber'])
    user['idnumber'] = user['idnumber'].astype(int)

    id_mapping = dict(zip(user['idnumber'], user['id']))

    questionnaire['id'] = questionnaire['id'].map(id_mapping)
    questionnaire = questionnaire.dropna(subset=['id'])
    questionnaire['id'] = questionnaire['id'].astype(int)
    questionnaire = questionnaire.rename(columns={'id':'userid'}).sort_values(by='userid')
    questionnaire['version'] = questionnaire.apply(assign_version, axis=1)
    return questionnaire