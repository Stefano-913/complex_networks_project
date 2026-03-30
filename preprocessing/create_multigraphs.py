import pandas as pd
import networkx as nx
import gc

from preprocessing_func import giant_component_only

def users_union_df(df_1, df_2):
    df_1 = df_1.copy()
    df_2 = df_2.copy()

    # to later tag edges with dataframe of origin
    df_1['layer_1'] = True
    df_2['layer_2'] = True

    df = pd.concat([df_1, df_2], ignore_index=True)
    df['layer_1'] = df['layer_1'].fillna(False)
    df['layer_2'] = df['layer_2'].fillna(False)

    return df


def users_intercept_df(df_1, df_2, source_col='source', destin_col='target'):
    df_1 = df_1.copy()
    df_2 = df_2.copy()

    nodes1 = pd.unique(df_1[[source_col, destin_col]].to_numpy().ravel())
    nodes2 = pd.unique(df_2[[source_col, destin_col]].to_numpy().ravel())
    common = set(nodes1) & set(nodes2)

    # filter edges to common-node induced subgraphs
    df_1_sub = df_1[df_1[source_col].isin(common) & df_1[destin_col].isin(common)].copy()
    df_2_sub = df_2[df_2[source_col].isin(common) & df_2[destin_col].isin(common)].copy()

    # to later tag edges with dataframe of origin
    df_1_sub['layer_1'] = True
    df_2_sub['layer_2'] = True

    df = pd.concat([df_1_sub, df_2_sub], ignore_index=True)
    df['layer_1'] = df['layer_1'].fillna(False)
    df['layer_2'] = df['layer_2'].fillna(False)

    return df


def create_multigraph(df, source_col='source', destin_col='target'):
    
    edge_attr_cols = ["weight", "layer_1","layer_2"]
    G = nx.from_pandas_edgelist(df, source=source_col, target=destin_col,
                                edge_attr=edge_attr_cols, create_using=nx.MultiDiGraph())
    nx.set_node_attributes(G, values="nan", name="user_annotation")
    nx.set_node_attributes(G, values=df.set_index("user.id")["user_annotation"].to_dict(), name="user_annotation")

    return G


df_vacc = pd.read_csv(filepath_or_buffer="dataframes/standalone/cleaned/df_vaccine.csv.gz", compression='gzip', header=0, 
                       dtype={"user.id":str, 
                              "retweeted_status.user.id":str, 
                              "user_annotation":str
                              })
df_zan = pd.read_csv(filepath_or_buffer="dataframes/standalone/cleaned/df_ddlzan.csv.gz", compression='gzip', header=0, 
                       dtype={"user.id":str, 
                              "retweeted_status.user.id":str, 
                              "user_annotation":str
                              })
df_immigraz = pd.read_csv(filepath_or_buffer="dataframes/standalone/cleaned/df_immigraz.csv.gz", compression='gzip', header=0, 
                       dtype={"user.id":str, 
                              "retweeted_status.user.id":str, 
                              "user_annotation":str
                              })

df_combinations = {"vacc_zan":[df_vacc,df_zan],"vacc_immigr":[df_vacc,df_immigraz],"zan_immigr":[df_zan,df_immigraz]}

source_col = "user.id"
destin_col = "retweeted_status.user.id"

for df_name, (df_1, df_2) in df_combinations.items():
    df = users_union_df(df_1,df_2)
    G = create_multigraph(df, source_col=source_col, destin_col=destin_col)

    G, df = giant_component_only(G,df)

    df.to_csv("dataframes/multi_union/cleaned/df_"+df_name+".csv.gz")
    nx.write_gml(G, "graphs/multi_union/cleaned/network_"+df_name+".gml")

    del df, G
    gc.collect()

    df = users_intercept_df(df_1,df_2, source_col=source_col, destin_col=destin_col)
    G = create_multigraph(df, source_col=source_col, destin_col=destin_col)

    G, df = giant_component_only(G,df)

    df.to_csv("dataframes/multi_inter/cleaned/df_"+df_name+".csv.gz")
    nx.write_gml(G, "graphs/multi_inter/cleaned/network_"+df_name+".gml")

    del df, G
    gc.collect()