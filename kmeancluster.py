# -*- coding: utf-8 -*-
"""
Created on Thu Feb 19 09:49:28 2026

@author: Feng
"""

import os, pickle
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def kmeanmodel(data_encode, X_num, cat_name, X_cat_encoded, categorical_index_list, continuous_index_list, filtered, path):
    #Scale all continuous variables
    scaler = StandardScaler()
    X_num_k = scaler.fit_transform(X_num)
    X_num_k = pd.DataFrame(X_num_k, columns=X_num.columns)
    
    # Reduce dummy influence by dividing by number of levels
    for var in cat_name:
        dummies = [c for c in X_cat_encoded.columns if c.startswith(var)]
        n_levels = len(dummies)
        X_cat_encoded[dummies] = X_cat_encoded[dummies] / np.sqrt(n_levels)
        
    X_train_k = pd.concat([X_num_k, X_cat_encoded],axis=1)
    X_train_k_filtered = X_train_k[filtered]
    
    # Find optimal K using elbow method
    inertias = []
    K_range = range(2, 16)
    for k in K_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_train_k_filtered)
        inertias.append(km.inertia_)
    
    plt.figure(figsize=(8, 5))
    plt.plot(K_range, inertias, 'bo-')
    plt.xlabel('Number of Clusters (K)')
    plt.ylabel('Inertia')
    plt.title('Elbow Method')
    plt.savefig(os.path.join(path, 'Elbow Method.png'), bbox_inches='tight', dpi=150)
    plt.close()
    
    # Also use silhouette score
    for k in K_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_train_k_filtered)
        sil = silhouette_score(X_train_k_filtered, labels, sample_size=10000)
        print(f"K={k}: Silhouette = {sil:.4f}")
        
    # Profile each cluster
    km = KMeans(n_clusters=9, random_state=42, n_init=10) #use the optimal number of clusters, 9
    km.fit(X_train_k_filtered)
    pickle.dump(km, open(os.path.join(path,'model_kmean.pkl'), 'wb'))
    data_encode['cluster'] = km.predict(X_train_k_filtered)
    data_encode.iloc[:,categorical_index_list] = data_encode.iloc[:,categorical_index_list].fillna('Missing')
    numeric_profile = data_encode.groupby('cluster')[data_encode.columns[continuous_index_list]].mean().round(3)
    categorical_profile = data_encode.groupby('cluster')[data_encode.columns[categorical_index_list[:-2]]].agg(
        lambda x: x.mode()
    )
    
    profile = pd.concat([numeric_profile, categorical_profile],axis=1)
    profile.to_csv(os.path.join(path,'clusterprofile.csv'))