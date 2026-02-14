import model_simple_neural_network as msnn
import _pickle as cPickle

file_path='../1c_data/data_dict.pkl'
print ('getting data from file',file_path)
#file_path='../1c_data/test_data_dict.pkl'
with open(file_path,'rb') as handle:
    data_dict = cPickle.load(handle)    
        
nn_feats=features.lr_feats
        
nn_data_dict=msnn.preprocess_nn_features_for_simple(data_dict, nn_feats)
        
print ('using %d features'%len(nn_feats))
       
msnn.run(nn_data_dict,len(nn_feats))