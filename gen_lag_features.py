import pandas as pd 
import time
from downcast_dtypes import downcast_dtypes
import gc 
def go(data, lag_feats, lag_list=[1,2,3,4,5,6,7,14,21,28]):

	#lag_feats=['target',
    #       'shop_item_item_price_median', 'shop_item_sales_sum', 'shop_target',
    #       'shop_item_price_median', 'shop_sales_sum', 'item_target',
    #       'item_item_price_median', 'item_sales_sum', 'category_target',
    #       'category_item_price_median', 'category_sales_sum']

	key_feats=['item_id','shop_id']
	df_all_lag_features=data[key_feats+['date_block_num']]

	for i in lag_list:
		df_lagged=data[key_feats+lag_feats]
		df_lagged['date_block_num']=data['date_block_num']+i
		df_lagged.columns=[f+'_lag'+str(i) if f in lag_feats else f for f in df_lagged.columns]
		df_all_lag_features=pd.merge(df_all_lag_features,df_lagged,
					  on=key_feats+['date_block_num'],
					  how='left').fillna(0)
   
	df_all_lag_features=downcast_dtypes(df_all_lag_features)
	del df_lagged
	gc.collect();


	return df_all_lag_features