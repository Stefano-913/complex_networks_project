import networkx as nx
import scipy.sparse as sp
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import random

import numpy as np
from scipy import sparse as sp
import numpy as np
from pathlib import Path
import pickle as pkl
import torch
from torch_geometric.data import Data
from torch_geometric.transforms import NormalizeFeatures
from torch_geometric.utils.convert import from_networkx


def is_file_present(dataset_name):
    file_path = "evaluation/DMGI/data/{}.pkl".format(dataset_name)

    if not Path(file_path).is_file():
        return False
    return True

vector_like_feats = ["norm_label", "norm_leiden",
                    "fa2_detailed","layout_detailed",
                    "node2vec_multi"]

def convert_graph_format(graph, dataset_name):
    G = nx.read_gml(graph)

    # node names are required to be numbered from 1 onwards, 
    # currently named according to "user.id"
    map_node_renaming = dict([(node,index) for index,node in enumerate(G.nodes())])
    G = nx.relabel_nodes(G, map_node_renaming)

    labeled_nodes = [n for n,v in G.nodes(data=True) if v["user_annotation"] in ["ProVax","Neutral","AntiVax"]]
    
    # ----- setting up the masks -----

    train_mask = torch.zeros(len(list(G.nodes())), dtype=torch.bool)
    val_mask = torch.zeros(len(list(G.nodes())), dtype=torch.bool)
    test_mask = torch.zeros(len(list(G.nodes())), dtype=torch.bool)

    #https://datascience.stackexchange.com/questions/99706/how-train-test-split-works-for-graph-neural-networks
    temp_nodes, test_nodes = train_test_split(labeled_nodes, test_size=0.2, random_state=0, stratify=[G.nodes()[node]['user_annotation'] for node in labeled_nodes])
    train_nodes, val_nodes = train_test_split(temp_nodes, test_size=0.25, random_state=0, stratify= [G.nodes[node]['user_annotation'] for node in temp_nodes])

    train_mask[torch.tensor(list(train_nodes), dtype=torch.long)] = True
    val_mask[torch.tensor(list(val_nodes), dtype=torch.long)] = True
    test_mask[torch.tensor(list(test_nodes), dtype=torch.long)] = True

    num_feats = max(len(feats) for n, feats in G.nodes(data=True))
    nx.set_node_attributes(G, {n: torch.zeros(num_feats, dtype=torch.float) for n in G.nodes()}, "x")

    # hot one encoding the annotations
    labels = [G.nodes[n]['user_annotation'] for n in labeled_nodes]
    le = LabelEncoder()
    labels = le.fit_transform(labels)

    # -1 for unlabeled nodes
    y = torch.full((G.number_of_nodes(),), -1, dtype=torch.long)
    y[torch.tensor(labeled_nodes, dtype=torch.long)] = torch.tensor(labels, dtype=torch.long)


    for n, val in zip(G.nodes(), y):
        for feature in vector_like_feats:
                    if feature in G.nodes[n]:
                        del G.nodes[n][feature]

        G.nodes[n]['y'] = int(val)

        vec = torch.zeros(num_feats, dtype=torch.float)
        for i, feature in enumerate(list(G.nodes[n].keys())):
            if feature in ("x","y"):
                continue

            vec[i] = float(G.nodes[n][feature])
            del G.nodes[n][feature]
        G.nodes[n]["x"]=vec

    y_list = [G.nodes[n]['y'] for n in G.nodes()]

    pyg_graph = from_networkx(G, group_node_attrs = 'all', group_edge_attrs='all')
    pyg_graph.y=torch.tensor(y_list, dtype=int)

    pyg_graph.train_mask = train_mask
    pyg_graph.val_mask = val_mask
    pyg_graph.test_mask = test_mask
    pyg_graph.num_classes = 3

    x = pyg_graph.x[pyg_graph.train_mask]
    y = torch.nn.functional.one_hot(pyg_graph.y[pyg_graph.train_mask], num_classes=pyg_graph.num_classes).to(torch.float)

    tx = pyg_graph.x[pyg_graph.test_mask]
    ty = torch.nn.functional.one_hot(pyg_graph.y[pyg_graph.test_mask], num_classes=pyg_graph.num_classes).to(torch.float)

    allx = pyg_graph.x[pyg_graph.train_mask | pyg_graph.val_mask]
    ally = torch.nn.functional.one_hot(pyg_graph.y[pyg_graph.train_mask | pyg_graph.val_mask], num_classes=pyg_graph.num_classes).to(torch.float)

    for n in G.nodes():
        G.add_edge(n, n)
        key = max(G[n][n].keys())
        G[n][n][key]['weight'] = 0
        G[n][n][key]['layer_1'] = 1
        G[n][n][key]['layer_2'] = 1

    sub_layer_1 = G.edge_subgraph((u, v, k) for u, v, k, d in G.edges(keys=True, data=True) if d.get('layer_1')==1)
    adj_1 = nx.adjacency_matrix(sub_layer_1)    

    sub_layer_2 = G.edge_subgraph((u, v, k) for u, v, k, d in G.edges(keys=True, data=True) if d.get('layer_2')==1)
    adj_2 = nx.adjacency_matrix(sub_layer_2)

    idx_train = np.array([i for i, v in enumerate(pyg_graph.train_mask) if v])

    idx_val = np.array([i for i, v in enumerate(pyg_graph.val_mask) if v])

    idx_test = np.array([i for i, v in enumerate(pyg_graph.test_mask) if v])

    
    pyg_graph.y = torch.nn.functional.one_hot(pyg_graph.y, num_classes=pyg_graph.num_classes).to(torch.float)

    dict_to_save = { "train_idx": idx_train, 
                    "val_idx": idx_val, 
                    "test_idx": idx_test, 
                    "feature": sp.csr_matrix(pyg_graph.x.cpu().numpy()), 
                    "label": pyg_graph.y,
                    "MDM": adj_1,
                    "MAM": adj_2
    }

    path = f"evaluation/DMGI/data/{dataset_name}.pkl"
    with open(path, "wb") as f:
        pkl.dump(dict_to_save, f, protocol=pkl.HIGHEST_PROTOCOL)