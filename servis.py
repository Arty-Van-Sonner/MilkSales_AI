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

autorization_file_full_name = '/home/sysadmin/python3/minzag/autorization/' + 'pass.csv'
data_from_1c_dir_full_name = '/home/sysadmin/python3/minzag/data_from_1c'
data_zip_file_full_name = data_from_1c_dir_full_name + '/data.zip'
setting_file_full_name = data_from_1c_dir_full_name + '/Setting.info'
home_dir_full_name = '/home/sysadmin/python3/simple_neural_network'


class Soap(ServiceBase):
    
    @rpc(Unicode, Unicode, _returns=Unicode)
    def Autorization(ctx, Login, Password):
        CodAutorization = False
        rezult = 'error'
        pass_csv=pd.read_csv(autorization_file_full_name, sep=';')
        for index, row in pass_csv.iterrows():
            if row['Login'] == Login and row['Password'] == Password:
                CodAutorization = row['Autorization']
                rezult = 'ok'
    
        entry = {}
        entry['rezult'] = rezult
        entry['CodAutorization'] = CodAutorization
        print('Запрос авторизации, Пользователь: ' + Login + ' Пароль:' + Password)
        return entry
    
    @rpc(Unicode, Unicode, Unicode, _returns=Unicode)
    def Post_File_Data(ctx, Autorization, File_Data, Setting):
        
        print('1. Получение данных по коду авторизации: ' + Autorization)
        #Проверим код авторизации
        pass_csv=pd.read_csv(autorization_file_full_name, sep=';')
        
        rezult = 'error'
        for index, row in pass_csv.iterrows():
            if row['Autorization'] == Autorization:
                rezult = 'ok'
        
        entry = {}
        entry['rezult'] = rezult
        
        if rezult == 'error':
            return entry
        
        #Распакуем данные
        NameFile = data_zip_file_full_name
        with open(NameFile, 'wb') as fh:
            fh.write(base64.b64decode(File_Data))
            fh.close()
        
        fantasy_zip = zipfile.ZipFile(NameFile)
        fantasy_zip.extractall(home_dir_full_name)
        fantasy_zip.close()
        
        #Прочитаем настройки и сохраним в файл
        f = open(setting_file_full_name, 'w')
        f.write(Setting)
        f.close()
        
        #Запустим обработку данных
        run_all_data.go()
       
        print('2. Получены данные по коду авторизации: ' + Autorization)
        return entry
    @rpc(Unicode, _returns=Unicode)
    def Fit_model(ctx, Autorization):
        pass_csv=pd.read_csv(autorization_file_full_name, sep=';')
        
        rezult = 'error'
        for index, row in pass_csv.iterrows():
            if row['Autorization'] == Autorization:
                rezult = 'ok'
        
        entry = {}
        entry['rezult'] = rezult
        
        if rezult == 'error':
            return entry
        
        print('Начало обучения нейросети: ' + Autorization)
        
        print("тип submission = ",end='') 
        file_path='1c_data/data_dict.pkl'
        print ('getting data from file',file_path)
        #file_path='../1c_data/test_data_dict.pkl'
        with open(file_path,'rb') as handle:
            data_dict = cPickle.load(handle)    
        
        nn_feats=features.lr_feats
        
        nn_data_dict=msnn.preprocess_nn_features_for_simple(data_dict, nn_feats)
        
        print ('using %d features'%len(nn_feats))
       
        msnn.run(nn_data_dict, data_dict_for_test, len(nn_feats))
         
        print('Окончание обучения нейросети: ' + Autorization)
        
        return entry
    @rpc(Unicode, _returns=Unicode)
    def Make_prediction(ctx, Autorization):
        
        #Проверим код авторизации
        pass_csv=pd.read_csv(autorization_file_full_name, sep=';')
        
        rezult = 'error'
        for index, row in pass_csv.iterrows():
            if row['Autorization'] == Autorization:
                rezult = 'ok'
        
        entry = {}
        entry['rezult'] = rezult
        entry['data'] = ''
        if rezult == 'error':
            return entry
        
        file_path='1c_data/data_dict.pkl'
        
        with open(file_path,'rb') as handle:
            data_dict = cPickle.load(handle)
        
        test_file_path='1c_data/simple_nn_X_pred.pkl'
        pred=msnn.make_prediction(test_file_path)
        
        data_dict['X_pred']['item_pred']=pred
        
        submission = data_dict['X_pred']
        name_prediction ='submission_nn_simple_%s.csv'%time.strftime("%Y%m%d-%H%M%S")

        name_zip ='file_prediction.zip'
        name_json ='file_prediction_%s.json'%time.strftime("%Y%m%d-%H%M%S") 
        
        submission.to_csv(name_prediction, index=False)
        print ('saved submission to local')        
  
        names_columns = ['shop_id','item_id','date_block_num','item_pred']
        
        #print(submission.columns)
        df_to_1C = submission[names_columns]
        df_to_1C.to_json(name_json)
        
        jungle_zip = zipfile.ZipFile(name_zip, 'w')
        jungle_zip.write(name_json, compress_type=zipfile.ZIP_DEFLATED)
 
        jungle_zip.close()
        
        with open(name_zip, 'rb') as fh:
        	enc_str = base64.b64encode(fh.read()).decode()
        	fh.close()       
        
        entry['data'] = enc_str
        
        return entry
        #return submission.to_json()
app = Application([Soap], tns='Test', in_protocol=JsonDocument(), out_protocol=JsonDocument())
application = WsgiApplication(app,max_content_length=157286400 )
if __name__ == '__main__':
	from wsgiref.simple_server import make_server
	server = make_server('0.0.0.0', 8000, application)
	server.serve_forever()
    