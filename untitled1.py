from spyne import Application, rpc, ServiceBase, Unicode
import base64
from lxml import etree
from spyne.protocol.soap import Soap11
from spyne.protocol.json import JsonDocument
from spyne.server.wsgi import WsgiApplication
import model_simple_neural_network as msnn
import run_all_data
import _pickle as cPickle
import time
import pandas as pd
import zipfile
import features
import json

file_path='../1c_data/data_dict.pkl'
        
with open(file_path,'rb') as handle:
    data_dict = cPickle.load(handle)
        
test_file_path='../1c_data/simple_nn_X_pred.pkl'
pred=msnn.make_prediction(test_file_path)
        
data_dict['X_pred']['item_pred']=pred
        
submission = data_dict['X_pred']
name_prediction ='submission_nn_simple_%s.csv'%time.strftime("%Y%m%d-%H%M%S")

name_zip ='file_prediction.zip'
name_json ='file_prediction_%s.csv'%time.strftime("%Y%m%d-%H%M%S") 
        
submission.to_csv(name_prediction, index=False)
print ('saved submission to local')        
  
names_columns = ['shop_id','item_id','date_block_num','item_pred']
        
#print(submission.columns)
df_to_1C = submission[names_columns]
df_to_1C.to_csv(name_json)
        
jungle_zip = zipfile.ZipFile(name_zip, 'w')
jungle_zip.write(name_json, compress_type=zipfile.ZIP_DEFLATED)
 
jungle_zip.close()
      
   