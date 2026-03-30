import networkx as nx
import pandas as pd
import numpy as np
import gc

from fa2_modified import ForceAtlas2
from node2vec import Node2Vec
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def in_out_degree(df, G):
    nodes_with_attr = [n for n,v in G.nodes(data=True) if v["user_annotation"]!="nan"]
    out_degrees = dict(G.out_degree(nodes_with_attr))
    df["out_degree"]=df["user.id"].map(out_degrees)

    in_degrees = dict(G.in_degree(nodes_with_attr))
    df["in_degree"]=df["user.id"].map(in_degrees)
  
    return df

def calculate_clustering(df, G):
    df["clustering"]=0.

    clustering = nx.clustering(G, nodes=None, weight="weight")
    df["clustering"]=df["user.id"].map(clustering)

    return df

def calculate_hub_authority(df, G):
    df["hub_value"]=0.
    df["authority_value"]=0.

    hits=nx.hits(G, max_iter=100, tol=1e-08, nstart=None, normalized=True)

    hubness_dict = hits[0]
    df["hub_value"] = df["user.id"].map(hubness_dict)

    authority_dict = hits[1]
    df["authority_value"] = df["user.id"].map(authority_dict)

    return df

def degree_centrality(df, G_undir):
    if G_undir.is_directed()==True:
        G_undir = G_undir.to_undirected()

    feature_dc_dict = nx.degree_centrality(G_undir)
    feature_dc_dict = {str(a): x for a, x in feature_dc_dict.items()}

    df['degree_centrality'] = df["user.id"].map(feature_dc_dict)
    return df

def lap_centrality(df, G_undir):
    if G_undir.is_directed()==True:
        G_undir=G_undir.to_undirected()

    degree = dict(G_undir.degree(weight="weight"))
    sqrd_degree = sum(d*d for d in degree.values())
    sum_weights = sum((data.get("weight", 1.0))**2 for u, v, data in G_undir.edges(data=True))
    
    lap_energy = sqrd_degree + 2 * sum_weights

    lap_centrality = {}
    nodes_with_attr = [n for n,v in G_undir.nodes(data=True) if v["user_annotation"] in ["ProVax","Neutral","AntiVax"]]
    
    for node in nodes_with_attr:
        energy_loss = degree[node] * degree[node]

        for u, data in G_undir[node].items():
            weight = data.get("weight", 1.0)
            energy_loss += 2 * degree[u] * weight + weight*weight

        lap_centrality[node] = energy_loss / lap_energy

    df["lap_cen"] = df["user.id"].map(lap_centrality)
    return df

def node2vec(df, G_undir):
    df["node2vec"] = pd.NA

    if G_undir.is_directed():
        G_undir = G_undir.to_undirected()

    mapping = {n: str(n) for n in G_undir.nodes()}
    G_str = nx.relabel_nodes(G_undir, mapping)
    nx.set_node_attributes(G_str, None, "user_annotation")

    n2v = Node2Vec(
        G_str,
        dimensions=10,
        # used in multi vaccine - ddlzan
        walk_length=5,         
        num_walks=10,

        # used in multi vaccine - immigr
        #walk_length=25,         
        #num_walks=40,

        # used in vaccine
        #walk_length=30,         
        #num_walks=50,

        # used for immigraz and ddlzan           
        #walk_length=50,         
        #num_walks=100,           
        workers=1,              
        p=1,
        q=0.5,
    )

    model = n2v.fit(
        window=5,               
        min_count=1,
        batch_words=4,        
        epochs=5,
    )

    del G_str, n2v, mapping
    gc.collect()

    score_map = {"AntiVax": -1, "Neutral": 0, "ProVax": 1}

    nodes_attr = [str(n) for n, v in G_undir.nodes(data=True) if v.get("user_annotation") in ["ProVax", "Neutral", "AntiVax"]]
    for node in nodes_attr:

        rows = df.index[df["user.id"] == str(node)]
        if rows.empty:
            continue

        similar_nodes = model.wv.most_similar(str(node), topn=30)

        neighbors_in_df = []
        for similar_key, _ in similar_nodes:
            match_rows = df.index[df["user.id"] == similar_key]
            if not match_rows.empty:
                match_rows_ann = df.loc[match_rows[0], "user_annotation"]
                if not pd.isna(match_rows_ann):
                    neighbors_in_df.append(match_rows_ann)

            if len(neighbors_in_df)>=5:
                break

        n2v_score = sum([score_map[neighbor] for neighbor in neighbors_in_df if not pd.isna(neighbor)])
        df.at[rows[0], "node2vec"] = n2v_score

    return df

def node2vec_multi(df, G_undir):
    if not isinstance(G_undir, nx.MultiDiGraph):
        raise TypeError("Graph must be a Multigraph in order to apply function 'node2vec_multi'")

    df["node2vec_multi"] = pd.NA

    if G_undir.is_directed():
        G_undir = G_undir.to_undirected()

    mapping = {n: str(n) for n in G_undir.nodes()}
    G_str = nx.relabel_nodes(G_undir, mapping)
    nx.set_node_attributes(G_str, None, "user_annotation")

    # Keep only the nodes involved in an edge belonging to the designated layer.
    # Create a set first to avoid duplicates.
    nodes_l1 = list({x for u,v,d in G_undir.edges(data=True) if d.get("layer_1") == 1 for x in (u,v)})
    layer_1 = G_str.subgraph(nodes_l1).copy()

    nodes_l2 = list({x for u,v,d in G_undir.edges(data=True) if d.get("layer_2") == 1 for x in (u,v)})
    layer_2 = G_str.subgraph(nodes_l2).copy()

    del G_str, mapping

    layer_embeddings = {}
    for layer in [layer_1,layer_2]:
        n2v = Node2Vec(
            layer,
            dimensions=10,
            # used in vaccine
            walk_length=30,         
            num_walks=50,

            # used for immigraz-ddlzan           
            #walk_length=50,         
            #num_walks=100,           
            workers=1,              
            p=1,
            q=0.5,
        )

        model = n2v.fit(
            window=5,               
            min_count=1,
            batch_words=4,        
            epochs=5,
        )

        del n2v
        gc.collect()

        nodes_attr = [str(n) for n, v in layer.nodes(data=True) if v.get("user_annotation") in ["ProVax", "Neutral", "AntiVax"]]
        
        for node in nodes_attr:
            
            if str(node) in layer_embeddings.keys():
                layer_embeddings[str(node)].append(model.wv[node])
            else:
                layer_embeddings[str(node)]=[model.wv[node]]

    for node in nodes_attr:
        rows = df.index[df["user.id"] == str(node)]
        if rows.empty:
            continue

        df.at[rows[0], "node2vec_multi"] = np.mean(layer_embeddings[str(node)])
                                                    
    return df

def layout(df, G_undir):

    df = df.copy()
    df["layout"] = pd.NA

    G_undir = nx.relabel_nodes(G_undir, lambda n: str(n))

    pos = nx.spring_layout(G_undir, dim=2, seed=0)
    df["layout_detailed"] = df["user.id"].astype(str).map(pos)

    nodes = list(pos.keys())
    pos_matrix = np.array([pos[n] for n in nodes])

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(pos_matrix)
    pca = PCA(n_components=1)
    pca_result = pca.fit_transform(scaled_features).flatten()
    node_to_layout = dict(zip(nodes, pca_result))

    df["layout"] = df["user.id"].astype(str).map(node_to_layout)

    return df

def fa2(df, G_undir):

    df["fa2"] = pd.NA

    G_undir = nx.relabel_nodes(G_undir, lambda n: str(n))

    fa2_inst = ForceAtlas2(
        outboundAttractionDistribution=False,
        linLogMode=False,
        adjustSizes=False,
        gravity=0.3,
        jitterTolerance=0.5,
        barnesHutOptimize=True,
        barnesHutTheta=1.2,
        scalingRatio=0.8,
        strongGravityMode=False,
        verbose=False,
    )

    pos_dict = fa2_inst.forceatlas2_networkx_layout(G = G_undir, iterations = 100)
    df["fa2_detailed"] = df["user.id"].astype(str).map(pos_dict)

    scaler = StandardScaler()
    pos_matrix = np.array([pos_dict[n] for n in pos_dict.keys()])
    scaled_features = scaler.fit_transform(pos_matrix)
    pca = PCA(n_components=1)
    pca_result = pca.fit_transform(scaled_features).flatten()
    node_to_layout = dict(zip(list(pos_dict.keys()), pca_result))

    df["fa2"] = df["user.id"].astype(str).map(node_to_layout)

    return df

# Unify "layout" and "fa2" to try feed "layout" end position to fa2
def graphic(df, G_undir):

    df = df.copy()
    df["layout"] = pd.NA
    df["layout_detailed"] = [[] for _ in range(len(df))]

    df["fa2"] = pd.NA
    df["fa2_detailed"] = [[] for _ in range(len(df))]

    G_undir = nx.relabel_nodes(G_undir, lambda n: str(n))

    pos = nx.spring_layout(G_undir, dim=2, seed=0)
    df["layout_detailed"] = df["user.id"].astype(str).map(pos)

    nodes = list(pos.keys())
    pos_matrix = np.array([pos[n] for n in nodes])

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(pos_matrix)
    pca = PCA(n_components=1)
    pca_result = pca.fit_transform(scaled_features).flatten()
    node_to_layout = dict(zip(nodes, pca_result))

    df["layout"] = df["user.id"].astype(str).map(node_to_layout)

    #https://observablehq.com/@mef/forceatlas2-layout-settings-visualized
    fa2_inst = ForceAtlas2(
        adjustSizes=False,
        outboundAttractionDistribution=False,
        gravity=1,
        jitterTolerance=1,
        barnesHutOptimize=True,
        barnesHutTheta=1.2,
        scalingRatio=2,
        strongGravityMode=False,
        verbose=False
    )

    pos_dict = fa2_inst.forceatlas2_networkx_layout(G = G_undir, iterations = 100, pos = pos)
    df["fa2_detailed"] = df["user.id"].astype(str).map(pos_dict)
    del pos

    nodes = list(pos_dict.keys())
    pos_matrix = np.array([pos_dict[n] for n in nodes])

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(pos_matrix)
    pca = PCA(n_components=1)
    pca_result = pca.fit_transform(scaled_features).flatten()
    node_to_layout = dict(zip(nodes, pca_result))

    df["fa2"] = df["user.id"].astype(str).map(node_to_layout)

    return df

nx_funcs_list = {}
local_items = dict(locals())
for key, value in local_items.items():
    if callable(value) and value.__module__ == __name__:
        nx_funcs_list=dict(nx_funcs_list,**{key: value})
