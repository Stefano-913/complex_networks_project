import numpy as np
import pandas as pd
import ast
from scipy.optimize import linear_sum_assignment

all_dfs= ['dataframes/standalone/features/df_vaccine.csv.gz',
          'dataframes/standalone/features/df_ddlzan.csv.gz',
          'dataframes/standalone/features/df_immigraz.csv.gz']

df_names=["vacc","immigr","zan"]
    
user_leiden = {}
user_label = {}
for i, (dataframe,df_name) in enumerate(zip(all_dfs,df_names)):
    df=pd.read_csv(filepath_or_buffer = dataframe, compression='gzip', header=0, 
                   dtype=dict({"user.id":int,
                          "retweeted_status.user.id":str, 
                          "user_annotation":str}))
    #df = df[df["user_annotation"].isin(["AntiVax","Neutral","ProVax"])]

    n_leiden = max(len(ast.literal_eval(x)) for x in df['norm_leiden'].dropna())
    n_label = max(len(ast.literal_eval(x)) for x in df['norm_label'].dropna())

    print(df_name,"leiden communities:", n_leiden,"\n",
          df_name,"label communities:", n_label)

    for _, row in df.iterrows():
        uid = row.get("user.id")
        #leiden
        if pd.notna(row.get('norm_leiden')):
            leiden_scores = row['norm_leiden']
            leiden_scores = ast.literal_eval(leiden_scores)

        if uid not in user_leiden.keys():
            user_leiden[uid] = [[],[],[]]

        if len(leiden_scores)>0:
            user_leiden[uid][i] = int(np.asarray(leiden_scores).argmax())

        #label
        if pd.notna(row.get('norm_label')):
            label_scores = row['norm_label']
            label_scores = ast.literal_eval(label_scores)

        if uid not in user_label.keys():
            user_label[uid] = [[],[],[]]

        if len(label_scores)>0:
            user_label[uid][i] = int(np.asarray(label_scores).argmax())

index_1=0
index_2=2
leiden_list_1=[]
leiden_list_2=[]
for user, comms in user_leiden.items():
    if comms[index_1]==[] or comms[index_2]==[]:
        continue
    leiden_list_1.append(comms[index_1])
    leiden_list_2.append(comms[index_2])

leiden_coo_matrix = pd.crosstab(pd.Series(leiden_list_1),pd.Series(leiden_list_2))

cost = leiden_coo_matrix.values.max() - leiden_coo_matrix.values
rows, columns = linear_sum_assignment(cost)
leiden_coo_matrix = leiden_coo_matrix.iloc[rows, :].iloc[:, columns]
print("leiden matrix",leiden_coo_matrix)

label_list_1=[]
label_list_2=[]
for user, comms in user_label.items():
    if comms[index_1]==[] or comms[index_2]==[]:
        continue
    label_list_1.append(comms[index_1])
    label_list_2.append(comms[index_2])

label_coo_matrix = pd.crosstab(pd.Series(label_list_1),pd.Series(label_list_2))

cost = label_coo_matrix.values.max() - label_coo_matrix.values
rows, columns = linear_sum_assignment(cost)
label_coo_matrix = label_coo_matrix.iloc[rows, :].iloc[:, columns]
print("label matrix",label_coo_matrix)
