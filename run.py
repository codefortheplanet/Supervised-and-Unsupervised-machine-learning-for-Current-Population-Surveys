# -*- coding: utf-8 -*-
"""
Created on Thu Feb 19 15:22:58 2026

@author: Feng
"""

from cleaning import data_encoder, data_proc, lasso_reg
from xgboostmodel import xgboostmodel
from kmeancluster import kmeanmodel
import os

path = os.path.dirname(os.path.abspath(__file__))
data_file = "census-bureau.data"
header_file = "census-bureau.columns"
json_file_path = os.path.join(path, "asec2022_recode.json")
meta_file_path = os.path.join(path, "datacleaning.csv")


if __name__ == "__main__":
    data_encode, continuous_index_list, categorical_index_list = data_encoder(path, data_file, header_file, json_file_path, meta_file_path)
    X_train_final, X_test_final, y_train, y_test, w_train, w_test, cat_name, X_num, X_cat_encoded = data_proc(data_encode, continuous_index_list, categorical_index_list)
    X_train_filtered, X_test_filtered, filtered = lasso_reg(X_train_final, X_test_final, y_train, y_test, w_train, w_test, path)
    xgboostmodel(X_train_filtered, X_test_filtered, y_train, y_test, w_train, w_test, path)
    kmeanmodel(data_encode, X_num, cat_name, X_cat_encoded, categorical_index_list, continuous_index_list, filtered, path)