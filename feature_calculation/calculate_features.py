import networkx as nx
import pandas as pd
import numpy as np
import gc

import time
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from preprocessing.preprocessing_func import giant_component_only

import igraph as ig
from features import nx_funcs_list, ig_funcs_list, funcs_to_exe
 
# The features were calculated with a small subset of dataframes at a time,
# changing the path at the need. The multi-layered graphs also had their
# features calculated using this program.

file_name_list = ["vaccine","ddlzan","immigraz"]

for file_name in file_name_list:
    df = pd.read_csv(filepath_or_buffer="dataframes/standalone/cleaned/df_"+file_name+".csv.gz", compression='gzip', header=0, 
                       dtype={"user.id":str, 
                              "retweeted_status.user.id":str, 
                              "user_annotation":str
                              })

    df = df.groupby(['user.id',"user_annotation"], dropna=False)['user.id'].count().reset_index(name="weight")
    df.drop("weight", axis=1)
    df = df[df["user_annotation"]!="nan"]

    try:
        print("------",file_name,"------")
        
        G = nx.read_gml("graphs/standalone/cleaned/network_"+file_name+".gml")
        G.remove_node("NAN")
        G, df = giant_component_only(G,df)
        G_undir = G.to_undirected()
        print("Graph is connected", nx.is_connected(G_undir))
        mapping = {node: int(float(node)) for node in G_undir.nodes()}
        G_undir = nx.relabel_nodes(G_undir, mapping)
        nx.set_node_attributes(G_undir, values={node: int(float(node)) for node in G_undir.nodes() if pd.notna(node)}, name="name")
        g = ig.Graph.from_networkx(G_undir)
        for func_name in funcs_to_exe:
            if (not funcs_to_exe[func_name]):
                continue
            
            print(func_name," start")
            start = time.time()
            if func_name in nx_funcs_list.keys():
               func = nx_funcs_list[func_name]
               try:
                    df = func(df, G)
               except nx.NetworkXNotImplemented:
                    print("\nNot implemented")
                    gc.collect() 
                   
            if func_name in ig_funcs_list.keys():
               func = ig_funcs_list[func_name]
               df = func(df, g, G_undir)
            df.to_csv('dataframes/standalone/features/df_'+file_name+'_features_5.csv.gz')
            end = time.time()
            print(func_name,end - start)
            
            gc.collect()
        del G_undir
        del mapping
        del g
        gc.collect()

    except (KeyboardInterrupt):
        print("\nManually interrupted")
        gc.collect()


    features = list(df.columns)
    features.remove("user.id")
    features.remove("user_annotation")
    feature_mapping = {user: {feature: str(df.loc[index, feature]) for feature in features} for index, user in enumerate(df["user.id"])}
    
    G = nx.read_gml("graphs/standalone/cleaned/network_"+file_name+".gml")
    nx.set_node_attributes(G, feature_mapping)
    nx.write_gml(G, "graphs/standalone/features/network_"+file_name+"_features_5.gml")

    del G
    del feature_mapping
    del df
    gc.collect()