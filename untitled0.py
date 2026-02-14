import model_simple_neural_network as msnn
import _pickle as cPickle

file_path='../1c_data/data_dict.pkl'
        
with open(file_path,'rb') as handle:
    data_dict = cPickle.load(handle)
        
test_file_path='../1c_data/simple_nn_X_test.pkl'
pred=msnn.make_prediction(test_file_path)
        
data_dict['X_test']['item_cnt_month']=pred
        
submission = data_dict['X_test']
        
submission.to_csv('submission_nn_simple_%s.csv'%time.strftime("%Y%m%d-%H%M%S"), index=False)
print ('saved submission to local')