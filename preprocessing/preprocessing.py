import networkx as nx
import pandas as pd
import numpy as np
import gc
import json

from preprocessing_func import change_ref_df, import_dataframe, begin_ann_monitoring, end_ann_monitoring, remove_invalid_values, remove_og_tweets, giant_component_only
from preprocessing_func import reference_df, ann_monitoring

vaccine_file_path = "dataframes/original/df_vaccine.csv.gz"
vaccine_columns = {"id":str, 
                    "text":str, 
                    "user.id":str, 
                    "created_at":str, 
                    "retweeted_status.user.id":str, 
                    "annotation":str, 
                    "user_annotation":str, 
                    "user.screen_name":str
                    }

ddlzan_file_path = "dataframes/original/df_ddlzan.csv.gz"
ddlzan_columns = {"id":str, 
                    "text":str, 
                    "user.id":str, 
                    "created_at":str, 
                    "retweeted_status.user.id":str, 
                    "user.screen_name":str
                    }

immigraz_file_path = "dataframes/original/df_immigraz.csv.gz"
immigraz_columns = {"id":str, 
                    "text":str, 
                    "user.id":str, 
                    "created_at":str, 
                    "retweeted_status.user.id":str, 
                    "user.screen_name":str
                    }

file_path_list = [vaccine_file_path,ddlzan_file_path,immigraz_file_path]
column_list = [vaccine_columns,ddlzan_columns,immigraz_columns]
file_name_list = ["vaccine","ddlzan","immigraz"]

json_data=[]

for file_path, columns, file_name in zip(file_path_list, column_list, file_name_list):
    
    df=import_dataframe(file_path,columns)

    # The first dataframe in the list becomes the reference for the labels
    if reference_df.equals(pd.DataFrame()):
        reference_df = change_ref_df(df)
    
    # The function to begin the monitoring of annotations implicitly imports the
    # labels from the reference dataframe, in the case they aren't present already
    begin_ann_monitoring(df)
    
    df = remove_invalid_values(df,reference_df)
    
    df = remove_og_tweets(df)
    df = df.groupby(['user.id',"retweeted_status.user.id","user_annotation"], dropna=False)['id'].count().reset_index(name="weight")

    G = nx.from_pandas_edgelist(df, source="user.id", target="retweeted_status.user.id", edge_attr="weight", create_using=nx.DiGraph())
    nx.set_node_attributes(G, values=df.set_index("user.id")["user_annotation"].to_dict(), name="user_annotation")

    # There are users that are present in the dataframe (and graph) as it has been retweeted from them 
    # but their original tweet is missing, hence their ID never appears in "user.id" column and we need to
    # take it from the "retweeted_status.user.id" column instead if we want every node to have a "user_annotation" entry
    lost_og_users = set(df["retweeted_status.user.id"]).difference(set(df["user.id"]))
    lost_users_annotations = {user: {'user_annotation': 'nan'} for user in lost_og_users}
    nx.set_node_attributes(G, lost_users_annotations)

    G.remove_node("NAN") if G.has_node("NAN") else None

    G, df = giant_component_only(G,df)
    df.to_csv('dataframes/standalone/cleaned/df_'+file_name+'.csv.gz')
    nx.write_gml(G, "graphs/standalone/cleaned/network_"+file_name+".gml")

    # ----- In case a lighter more manageable graph is needed -----
    #weight_one_edges = [ (u, v) for u, v, data in G.edges(data=True) if data.get('weight') < 2 ]
    #G.remove_edges_from(weight_one_edges)

    #G, df = giant_component_only(G,df)
    #nx.write_gml(G, "graphs/standalone/reduced/network_"+file_name+"_reduced.gml")
    

    del G
    if not df.equals(reference_df):
        del df
    gc.collect()

    ann_monitoring_temp = [{"dataset": file_name, **item} for item in ann_monitoring]
    json_data.extend(ann_monitoring_temp)

    end_ann_monitoring()


with open("preprocessing/ann_monitoring.json", "w") as outfile:
    json.dump(json_data, outfile, indent=4, default=lambda x: list(x) if isinstance(x, tuple) else str(x))

