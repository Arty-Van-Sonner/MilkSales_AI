# generate data_dict and test_data_dict
import numpy as np
import pickle
import time
import _pickle as cPickle
import pandas as pd
import gc
import json


def go(data, target, testfit = False): #test параметр сделать по тест
    
    data_dict=dict()
    print ('spliting dataframe')
    #max_date_block_num = data.max()['date_block_num']
    
    json_data = json.load(open('../minzag/data_from_1c/Setting.info'))
    train_isin = json_data['train_isin']
    val_isin = json_data['val_isin']
    pred_isin = json_data['pred_isin']
    
    #train_isin = [max_date_block_num-13, max_date_block_num-12, max_date_block_num-11, max_date_block_num-10,
    #              max_date_block_num-9, max_date_block_num-8, max_date_block_num-7, max_date_block_num-6, max_date_block_num-5,
    #              max_date_block_num-4, max_date_block_num-3, max_date_block_num-2, max_date_block_num-1, max_date_block_num]
    
    #val_isin = [max_date_block_num-13, max_date_block_num-12, max_date_block_num-11, max_date_block_num-10,
    #              max_date_block_num-9, max_date_block_num-8, max_date_block_num-7]
    
    #test_isin = [max_date_block_num-6, max_date_block_num-5, max_date_block_num-4, max_date_block_num-3, 
    #              max_date_block_num-2, max_date_block_num-1, max_date_block_num]
    
    #pred_isin = [max_date_block_num-6, max_date_block_num-5, max_date_block_num-4, max_date_block_num-3, 
    #              max_date_block_num-2, max_date_block_num-1, max_date_block_num]
    
    df_train=data[data.date_block_num.isin(train_isin)]#все кроме валидации и теста
    df_val=data[data.date_block_num.isin(val_isin)]#28 дней назад от последней недели
    #df_test=data[data.date_block_num.isin(test_isin)]#Последняя неделя
    df_pred=data[data.date_block_num.isin(pred_isin)]#Последняя неделя
    
    data_dict={
            'X_train':df_train.drop(target,axis=1),
            'y_train':df_train[target],
            'X_val':df_val.drop(target,axis=1),
            'y_val':df_val[target],
            #'X_test':df_test.drop(target,axis=1)
            #'X_test':df_test,
            'X_pred':df_pred.drop(target,axis=1)
    }
    df_sample_train=df_train.groupby('date_block_num').head(10).reset_index(drop=True)
    df_sample_val=df_val.groupby('date_block_num').head(10).reset_index(drop=True)
    test_data_dict={
            'X_train': df_sample_train.drop('target',axis=1),
            'y_train': df_sample_train.target,
            'X_val': df_sample_val.drop('target',axis=1),
            'y_val': df_sample_val.target,
            #'X_test': df_test.drop(target,axis=1)[:10],
            'X_pred': df_pred.drop(target,axis=1)
    }
    print ('saving data_dict and test_data_dict to local')
    with open('1c_data/data_dict.pkl', 'wb') as handle:
        cPickle.dump(data_dict,handle,protocol=-1)
        
    with open('1c_data/test_data_dict.pkl', 'wb') as handle:
        cPickle.dump(test_data_dict,handle,protocol=-1)
        
    del df_train,df_val, df_sample_train,df_sample_val #df_test
    gc.collect();
    
    return data_dict, test_data_dict