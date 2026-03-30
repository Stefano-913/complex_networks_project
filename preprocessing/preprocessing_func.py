import pandas as pd
import networkx as nx
import numpy as np

from warnings import warn

reference_df = pd.DataFrame()

def change_ref_df(df):
    global reference_df
    reference_df = df
    return reference_df

def import_dataframe(file_path, columns):
    df=pd.read_csv(filepath_or_buffer=file_path, compression='gzip', 
                   header=0, dtype=columns)
    
    # remove any repeated IDs
    df = df.loc[~df.duplicated(subset=['id'])]

    return df

def import_annotations(df, reference_df):

    df['user_annotation'] = "nan"

    # to solve the issue of duplicates in either dataframes, a dictionary is used
    annotation_dict = reference_df.groupby('user.id')['user_annotation'].first().to_dict()
    annotation_dict = {user: (ann if ann is not None else np.nan) for user, ann in annotation_dict.items()}

    for index, row in df.iterrows():
        user_id = row['user.id']
        if user_id in annotation_dict:
            df.at[index, 'user_annotation'] = annotation_dict[user_id] 
    
    return df

ann_monitoring=[]

def annotations_summary(dataset, function, reference_df):
    user_ann_pro, user_ann_neut, user_ann_anti = 0, 0, 0

    # check if there are annotations at all first
    # if not, call another function to import them

    if isinstance(dataset, pd.DataFrame):
        if "user_annotation" not in dataset.columns:
            dataset = import_annotations(dataset, reference_df)

        users_df = dataset.groupby(['user.id', "user_annotation"])['id'].count().reset_index(name="count")
        user_ann_pro = (users_df["user_annotation"] == 'ProVax').sum()
        user_ann_neut = (users_df["user_annotation"] == 'Neutral').sum()
        user_ann_anti = (users_df["user_annotation"] == 'AntiVax').sum()


    elif isinstance(dataset, nx.Graph):
        user_ann_pro = len([x for x,y in dataset.nodes(data=True) if y.get('user_annotation') == "ProVax"   and not pd.isna(y.get('user_annotation'))])
        user_ann_neut = len([x for x,y in dataset.nodes(data=True) if y.get('user_annotation') == "Neutral" and not pd.isna(y.get('user_annotation'))])
        user_ann_anti = len([x for x,y in dataset.nodes(data=True) if y.get('user_annotation') == "AntiVax" and not pd.isna(y.get('user_annotation'))])

    else:
        warn("annotations summary failed to recognize the data type of the information")

    index = len(ann_monitoring) + 1
    ann_monitoring.append({"index":str(index), "func_name":function.__name__, "pro":str(user_ann_pro), "neut":str(user_ann_neut), "anti":str(user_ann_anti)})


def monitor_lost_annotations(function):
    def func(*args, **kwargs):
        global reference_df
        result = function(*args, **kwargs)
        annotations_summary(result, function, reference_df)
        return result
    return func


@monitor_lost_annotations
def begin_ann_monitoring(df):
    return df

def end_ann_monitoring():
    ann_monitoring.clear()

#   -----


@monitor_lost_annotations
def remove_invalid_values(df,reference_df):
    # check if valid entries.
    # make a mask with all conditions and apply once, so that vectorization
    # and memory storage are a bit improved

    invalid_mask = (
        pd.to_numeric(df["id"], errors='coerce').isna() | df["id"].isna() | #invalid_id
        df["text"].isna() | #invalid_text
        pd.to_numeric(df["user.id"], errors='coerce').isna() | df["user.id"].isna() | #invalid_user_id 
        pd.to_datetime(df.created_at, yearfirst=True,errors='coerce', utc=True).isna() | #invalid_time 
        pd.to_numeric(df["retweeted_status.user.id"], errors='coerce').isna() & (~df["retweeted_status.user.id"].isna()) | # invalid_retw_status 
        df['user.screen_name'].isna() #invalid_user_name
    )

    if df.equals(reference_df):
        additional_conditions = (
            ~(df["annotation"].isin(["ProVax", "Neutral", "AntiVax"])|(df["annotation"].isna())) | #invalid_annotation
            ~(df["user_annotation"].isin(["ProVax", "Neutral", "AntiVax"])|df["user_annotation"].isna()) #invalid_user_annotation
        )
        invalid_mask = invalid_mask | additional_conditions
    
    # if a closer inspection of the invalid values is needed
    #invalid_entries = df[invalid_mask] 
    #invalid_entries.to_csv('invalid_entries.csv', sep=';', index=False,header=True)

    df = df[~invalid_mask].reset_index(drop=True)
    return df


@monitor_lost_annotations
def remove_og_tweets(df):
    # i remove tweets that have "NaN" as retweeted_status.
    # these should not contribute to any weight or network property,
    # as they would only be artificial links between the original poster 
    # and a new made up "NaN" user

    original_tweets_mask = df["retweeted_status.user.id"].isna()
    
    retweeted_list = set(df["retweeted_status.user.id"])
    useful_users_mask = df["user.id"].isin(retweeted_list) & df["user_annotation"].isin(["ProVax","Neutral","NoVax"])
    
    useless_og_tweets_mask = ~original_tweets_mask | useful_users_mask

    df = df[useless_og_tweets_mask]

    self_retweets_mask = df['user.id']==df['retweeted_status.user.id']  
    df = df[~self_retweets_mask]
    return df

# ----- graph -----

@monitor_lost_annotations
def giant_component(G):
    giant_component = max(nx.connected_components(G), key=len)
    G_gc = G.subgraph(giant_component)
    
    return G_gc


def giant_component_only (G, df):
    G_undir = G.to_undirected()
    G_gc = giant_component(G_undir)

    nodes_outside_gc = set(G).difference(set(G_gc))
    G.remove_nodes_from(nodes_outside_gc)
    not_gc_indexes = df[df["user.id"].isin(nodes_outside_gc)].index

    df = df.drop(not_gc_indexes)
    df = df.reset_index(drop=True)
    return G, df