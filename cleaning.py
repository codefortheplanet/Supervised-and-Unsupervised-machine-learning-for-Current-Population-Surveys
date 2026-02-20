# -*- coding: utf-8 -*-
"""
Created on Sat Feb 14 20:50:48 2026

@author: Feng
"""
import os
import pickle
import pandas as pd
import json
import re
from itertools import combinations
import scipy.stats as stats
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import OneHotEncoder

def clean_label(text):
    text = re.sub(r'full-time', 'FT', text)
    text = re.sub(r'part -time', 'PT', text)    
    text = re.sub(r'\([^)]*\)', '', text)  # remove (...) and contents
    text = re.sub(r"['/,]", '', text)       # remove ' / ,
    text = re.sub(r'-', ' ', text)          # replace - with space
    text = re.sub(r'Bachelors', "Bachelor's", text)
    text = re.sub(r'Masters', "Master's", text)
    text = re.sub(r'vocational', 'vocation', text)
    text = re.sub(r'Associates', 'Associate', text)
    text = re.sub(r'PT', 'Part-time', text)
    text = re.sub(r'RP', 'reference person', text)
    text = re.sub(r'&', 'and', text)
    text = re.sub(r'<18', 'under 18', text)
    text = re.sub(r'Group Quarters', '', text)
    text = re.sub(r'under 1 year old', '', text)
    text = re.sub(r'the United States', 'US', text)
    text = re.sub(r'Puerto Rico', 'PR', text)
    text = re.sub(r'citizen of U S', 'US citizen', text)
    text = re.sub(r'American', 'US', text)
    text = re.sub(r'or older', 'and over', text) 
    text = re.sub(r'\?', 'Unknown', text) #Missing data        
    text = re.sub(r'\s+', ' ', text).strip() # clean up extra spaces
    return text

def regex_map(value, mapping):
    cleaned_value = clean_label(value)
    cleaned_value_list = cleaned_value.split(" ")
    list_length = len(cleaned_value_list)
    for inx, ref in mapping.items():
        match_num = 0
        for word in cleaned_value_list:
            word = re.escape(word)
            if re.search(word, ref, flags=re.IGNORECASE):
                match_num += 1
        if match_num == list_length:
            return inx
        else:
            continue

def data_encoder(path, data_file, header_file, json_file_path, meta_file_path):
    with open(os.path.join(path, header_file), 'r') as file:
        headers = [line.strip() for line in file]
    
    data = pd.read_csv(os.path.join(path,data_file), header=None, names=headers)
    meta_data = pd.read_csv(meta_file_path)
    
    with open(json_file_path) as file:
        json_data = json.load(file)
    
    # Point multiple keys to the same mapping
    json_data['PEFNTVTY'] = json_data['COUNTRY']
    json_data['PEMNTVTY'] = json_data['COUNTRY']
    json_data['PENATVTY'] = json_data['COUNTRY']
    
    cleanup_country = {
        'Columbia': 'Colombia',
        'Trinadad&Tobago': 'Trinidad and Tobago',
        'Holand-Netherlands': 'Netherlands',
        'Scotland': 'United Kingdom',
        'England': 'United Kingdom'
    }
    
    for col in ['country of birth self', 'country of birth mother', 'country of birth father']:
        data[col] = data[col].replace(cleanup_country)
    
    cleanup_country = {
        'Columbia': 'Colombia',
        'Trinadad&Tobago': 'Trinidad and Tobago',
        'Holand-Netherlands': 'Netherlands',
        'Scotland': 'United Kingdom',
        'England': 'United Kingdom'
    }
    
    for col in ['country of birth self', 'country of birth mother', 'country of birth father']:
        data[col] = data[col].replace(cleanup_country)
    
    data['hispanic origin'] = data['hispanic origin'].fillna('Do not know')
    
    #Convert wage to the dollar amount
    data['wage per hour'] = data['wage per hour']/100
    
    data_encode = pd.DataFrame()
    
    # Collect indecis of categorical and continues variables for later model use
    categorical_index_list = []
    continuous_index_list = []
    
    for i, header in enumerate(headers):
        row = meta_data[meta_data['Column_header'] == header]
        enc_header = row['Encoding_ASEC_Header'][i]
        categorical = row['Categorical'][i]
        if header == "fill inc questionnaire for veteran's admin":
            continue
        elif header == 'migration code-move within reg':
            data.loc[data[header] == 'Abroad', 'live in this house 1 year ago'] = 'outside the US'
            data_encode[enc_header] = data[header].apply(lambda x: regex_map(x, json_data[enc_header]))
            data_encode[enc_header] = data_encode[enc_header].astype(str)
            categorical_index_list.append(i)
        elif header == 'own business or self employed' or  header == 'veterans benefits' or header == 'detailed industry recode' or header == 'detailed occupation recode':
            data_encode[enc_header] = data[header].astype(str)
            categorical_index_list.append(i)
        elif header == 'wage per hour' or header == 'weight':
            data_encode[enc_header] = data[header].astype(np.float32)
            continuous_index_list.append(i)
        else:
            if categorical:
                print('process')
                data_encode[enc_header] = data[header].apply(lambda x: regex_map(x, json_data[enc_header]))
                data_encode[enc_header] = data_encode[enc_header].astype(str)
                categorical_index_list.append(i)
            else:
                data_encode[enc_header] = data[header].astype(np.float32)
                continuous_index_list.append(i)
    
    cleaned_encode_file = os.path.join(path,"cleaned_encode.csv")
    data_encode.to_csv(cleaned_encode_file)
    
    #renumber the indecis for dropping one column
    continuous_index_list = [index if index < 37 else index - 1 for index in continuous_index_list]
    categorical_index_list = [index if index < 37 else index - 1 for index in categorical_index_list]
    continuous_index_list.remove(24) #remove weight in the continuous variable list
    return data_encode, continuous_index_list, categorical_index_list


def data_proc(data_encode, continuous_index_list, categorical_index_list):
    #Class balance check
    label_count = data_encode['Custom_LABEL'].value_counts(dropna=True)
    ratio = label_count.iloc[0]/label_count.iloc[1]
    
    if ratio > 65/35:
        print ("Heavily imbalanced data, using stratified sampling")
    else:
        print ("Balance is in control, okay to use without stratified sampling")
    
    #Correlation/Multicollinearity
    #check between continues variables
    categorical_pairing = list(combinations(categorical_index_list,2))
    
    continuous_data = data_encode.iloc[:, continuous_index_list]
    continuous_matrix = continuous_data.corr()
    mask = (continuous_matrix.abs() > 0.5) & (continuous_matrix.abs() != 1)
    high_corr_con = continuous_matrix.where(mask).dropna(how='all', axis=0).dropna(how='all', axis=1)
    print(high_corr_con)
    
    categorical_results = []
    for col1, col2 in categorical_pairing:
        ct = pd.crosstab(data_encode.iloc[:, col1], data_encode.iloc[:, col2])
        v = stats.contingency.association(ct, method='cramer')
        categorical_results.append({'var1': col1, 'var2': col2, 'cramers_v': round(v, 4)})
    results_df = pd.DataFrame(categorical_results)
    high_coor_cat = results_df[results_df['cramers_v']> 0.5]
    print(high_coor_cat)
    
    #Find variables/categories for sparse cardinality 
    for index in categorical_index_list:
        if data_encode.iloc[:, index].nunique() > 10:
            num_sum = data_encode.iloc[:, index].value_counts(dropna=True)
            num_sum = num_sum[num_sum<30]
            if len(num_sum) > 0:
                print (f"Sparse cardinality found in {data_encode.columns[index]} and category {list(num_sum.index)}")
                print (num_sum)
    
    #SEPARATE CONTINUOUS AND CATEGORICAL
    
    X_cat = (data_encode.iloc[:, categorical_index_list[:-1]]).fillna('Missing')
    y_cat = data_encode.iloc[:, categorical_index_list[-1]].fillna('Missing')
    X_num = data_encode.iloc[:, continuous_index_list].fillna(np.nan)
    
    #FIT ENCODER ON TRAINING DATA
    encoder = OneHotEncoder(drop=None, sparse_output=False, handle_unknown='ignore')
    encoder.fit(X_cat)
    
    #Transform
    X_cat_encoded = pd.DataFrame(
        encoder.transform(X_cat),
        columns=encoder.get_feature_names_out(),
        index=data_encode.index
    )
    
    #COMBINE
    #X_encoded = pd.concat([X_num, X_cat_encoded], axis=1)
    
    weights = data_encode.iloc[:,24]
    
    # selected_features.k_feature_names_ 
    X_train_cat, X_test_cat, y_train, y_test, w_train, w_test = train_test_split(
        X_cat_encoded, y_cat, weights,
        test_size=0.2, stratify=y_cat, random_state=42
    )
    
    X_train_con, X_test_con, y_train, y_test, w_train, w_test = train_test_split(
        X_num, y_cat, weights,
        test_size=0.2, stratify=y_cat, random_state=42
    )
    
    # Scale numerical data for faster converge 
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_con)
    X_test = scaler.transform(X_test_con)
    X_train = pd.DataFrame(X_train, columns=X_train_con.columns)
    X_test = pd.DataFrame(X_test, columns=X_test_con.columns)
    
    X_train_cat = X_train_cat.reset_index(drop=True)
    X_test_cat = X_test_cat.reset_index(drop=True)
    
    X_train_final = pd.concat([X_train, X_train_cat], axis=1)
    X_test_final = pd.concat([X_test, X_test_cat], axis=1)
    
    y_train = y_train.astype(int)
    y_test = y_test.astype(int)
    
    cat_name = X_cat.columns
    return X_train_final, X_test_final, y_train, y_test, w_train, w_test, cat_name, X_num, X_cat_encoded


def lasso_reg(X_train_final, X_test_final, y_train, y_test, w_train, w_test, path):
    #Stepwise lasso logistic regression 
    model = LogisticRegression(penalty='l1', solver='liblinear', C=0.01, max_iter=10000)
    
    model.fit(X_train_final, y_train, sample_weight=w_train)
    
    
    coefs = pd.DataFrame({
        'feature': X_train_final.columns,
        'coef': model.coef_[0]
    })
    
    coefs.to_csv(os.path.join(path, 'lasso_coefs.csv'))
    pickle.dump(model, open(os.path.join(path,'model_lasso.pkl'), 'wb'))
    
    # Filter the variables of no or little association strength with the predicted label
    filtered = coefs[abs(coefs.coef)>0.01].feature.values
    X_train_filtered = X_train_final[filtered]
    X_test_filtered = X_test_final[filtered]
    print(f"\nSelected {len(filtered)} / {len(coefs)} features:")
    print(filtered)

    #test model performance
    # Predict probabilities
    y_pred_prob = model.predict_proba(X_test_final)[:, 1]
    
    # Binary cross-entropy (log loss)
    bce = log_loss(y_test, y_pred_prob, sample_weight=w_test)
    print(f"Binary Cross-Entropy (Log Loss) for LASSO regression: {bce:.4f}")
    
    # For context, compare with other metrics
    auc = roc_auc_score(y_test, y_pred_prob, sample_weight=w_test)
    print(f"AUC for LASSO regression: {auc:.4f}")
    
    # Baseline: always predicting the majority class probability
    baseline_prob = y_train.mean()
    bce_baseline = log_loss(y_test, [baseline_prob] * len(y_test), sample_weight=w_test)
    print(f"Baseline Log Loss for LASSO regression: {bce_baseline:.4f}")
    
    return X_train_filtered, X_test_filtered, filtered






