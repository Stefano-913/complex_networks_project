import networkx as nx

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

import torch
from torch_geometric.utils.convert import from_networkx

from pathlib import Path
import pickle as pkl

def are_files_present(dataset_name):
    appendices = ['x', 'y', 'tx', 'ty', 'allx', 'ally', 'graph']
    files_to_check = ["evaluation/DGI/data/{}/ind.{}.{}".format(dataset_name, dataset_name, appendice) for appendice in appendices]

    for file_path in files_to_check:
        if not Path(file_path).is_file():
            return False
    return True


vector_like_feats = ["norm_label", "norm_leiden",
                    "fa2_detailed","layout_detailed",
                    "node2vec_multi"]

def convert_graph_format(graph_file, dataset_name):
    G = nx.read_gml(graph_file)

    # node names are required to be numbered from 1 onwards, 
    # currently named according to "user.id"
    map_node_renaming = dict([(node,index) for index,node in enumerate(G.nodes())])
    G = nx.relabel_nodes(G, map_node_renaming)

    labeled_nodes = [n for n,v in G.nodes(data=True) if v["user_annotation"] in ["ProVax","Neutral","AntiVax"]]

    # ----- setting up the masks -----
    train_mask = torch.zeros(len(list(G.nodes())), dtype=torch.bool)
    val_mask = torch.zeros(len(list(G.nodes())), dtype=torch.bool)
    test_mask = torch.zeros(len(list(G.nodes())), dtype=torch.bool)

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
    pyg_graph.y = torch.tensor(y_list, dtype=int)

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

    graph = {n: list(G.neighbors(n)) for n in G.nodes()}
    test_idx_reorder = [i for i,flag in enumerate(test_mask) if flag]

    obj_to_save = {
        "x": x, "y": y, "tx": tx, "ty": ty,
        "allx": allx, "ally": ally, "graph": graph}
    
    for name, obj in obj_to_save.items():
        path = f"evaluation/DGI/data/{dataset_name}/ind.{dataset_name}.{name}"
        with open(path, "wb") as f:
            pkl.dump(obj, f, protocol=pkl.HIGHEST_PROTOCOL)

    with open(f"evaluation/DGI/data/{dataset_name}/ind.{dataset_name}.test.index", "w", encoding="utf-8") as f:
        for idx in test_idx_reorder:
            f.write(f"{idx}\n")
