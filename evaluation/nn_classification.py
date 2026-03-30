import networkx as nx
import pandas as pd
import numpy as np

from sklearn.preprocessing import LabelEncoder
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

import torch
from torch_geometric.data import Data
from torch_geometric.transforms import NormalizeFeatures
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

import matplotlib.pyplot as plt

from metrics import df_metrics, compute_metrics


graphs = ["graphs/standalone/features/network_vaccine.gml",
          "graphs/standalone/features/network_ddlzan.gml",
          "graphs/standalone/features/network_immigraz.gml",
          
          "graphs/multi_union/features/network_vacc_zan.gml",
          "graphs/multi_union/features/network_vacc_immigr.gml",
          "graphs/multi_union/features/network_zan_immigr.gml",
          
          "graphs/multi_inter/features/network_vacc_zan.gml",
          "graphs/multi_inter/features/network_vacc_immigr.gml",
          "graphs/multi_inter/features/network_zan_immigr.gml",]

datasets = ["vacc",
            "ddlzan",
            "immigr",
            
            "uni_vacc_zan",
            "uni_vacc_immigr",
            "uni_zan_immigr",
            
            "inter_vacc_zan",
            "inter_vacc_immigr",
            "inter_zan_immigr"]

df_details=[("/","vacc"),
            ("/","zan"),
            ("/","immigr"),
            
            ("union","vacc-zan"),
            ("union","vacc-immigr"),         
            ("union","zan-immigr"),

            ("inter","vacc-zan"),
            ("inter","vacc-immigr"),
            ("inter","zan-immigr")]

vector_like_feats = ["norm_label", "norm_leiden",
                    "fa2_detailed","layout_detailed",
                    "node2vec_multi"]

df_results = pd.DataFrame()
for graph, dataset, (data_merge_type, dataset_name) in zip(graphs, datasets, df_details):
    
    f = open("results/GCN/"+dataset+".txt", "w", encoding="utf-8")
    G = nx.read_gml(graph)

    # node names are required to be numbered from 1 onwards, 
    # currently named according to "user.id"
    map_node_renaming = dict([(node,index) for index, node in enumerate(G.nodes())])
    G = nx.relabel_nodes(G, map_node_renaming)

    labeled_nodes = [n for n,v in G.nodes(data=True) if v["user_annotation"] in ["ProVax","Neutral","AntiVax"]]

    # hot one encoding the annotations
    labels = [G.nodes[n]['user_annotation'] for n in labeled_nodes]
    le = LabelEncoder()
    labels = le.fit_transform(labels)

    # -1 for unlabeled nodes
    y = torch.full((G.number_of_nodes(),), -1, dtype=torch.long)
    y[torch.tensor(labeled_nodes, dtype=torch.long)] = torch.tensor(labels, dtype=torch.long)

    edges = [(node1,node2) for node1, node2, edge_feature in G.edges(data=True)]
    edges_attr = [edge_feature["weight"] for node1, node2, edge_feature in G.edges(data=True)]
    edge_index = torch.tensor(edges, dtype = torch.long).t()

    graph_features = [feature for feature in list(G.nodes(data=True))[0][1].keys()]
    graph_features.remove('user_annotation')
    graph_features.remove("weight")

    for feature in vector_like_feats:
        if feature in graph_features:
            graph_features.remove(feature)

    feature_matrix = torch.tensor([[0. for feature in graph_features] for n in list(G.nodes())])
    feature_matrix[labeled_nodes] = torch.tensor([[float(G.nodes[n].get(feature,0.)) for feature in graph_features] for n in labeled_nodes])

    data = Data(x = feature_matrix, edge_index=edge_index, edges_attr = edges_attr, y=y, num_nodes = G.number_of_nodes(), num_classes = 3)
    data = NormalizeFeatures()(data)
    feature_matrix =feature_matrix.float()
    feature_matrix = torch.nan_to_num(feature_matrix, nan=0.0)

    # ----- setting up the masks -----

    train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(data.num_nodes, dtype=torch.bool)

    #https://datascience.stackexchange.com/questions/99706/how-train-test-split-works-for-graph-neural-networks
    temp_nodes, test_nodes = train_test_split(labeled_nodes, test_size=0.2, random_state=0, stratify=[G.nodes()[node]['user_annotation'] for node in labeled_nodes])
    train_nodes, val_nodes = train_test_split(temp_nodes, test_size=0.25, random_state=0, stratify= [G.nodes[node]['user_annotation'] for node in temp_nodes])

    train_mask[torch.tensor(list(train_nodes), dtype=torch.long)] = True
    val_mask[torch.tensor(list(val_nodes), dtype=torch.long)] = True
    test_mask[torch.tensor(list(test_nodes), dtype=torch.long)] = True

    data.train_mask = train_mask
    data.val_mask = val_mask
    data.test_mask = test_mask

    # ----- Convolutional Neural Network -----

    class GCN(torch.nn.Module):
        def __init__(self, hidden_channels):
            super().__init__()
            torch.manual_seed(0)
            self.conv1 = GCNConv(data.num_node_features, hidden_channels)
            self.conv2 = GCNConv(hidden_channels, data.num_classes)

        def forward(self, x, edge_index):
            x = self.conv1(x, edge_index)
            x = x.relu()
            x = F.dropout(x, p=0.2, training=self.training)
            x = self.conv2(x, edge_index)
            return x

    bce_loss = torch.nn.BCEWithLogitsLoss()
    
    def reconstruced_loss(out, edge_index, num_nodes):
        node_1, node_2 = edge_index

        # dot product of the embeddings of real edges
        # to estimate how likely they are
        # and create positive labels for them
        pos_logits = (out[node_1] * out[node_2]).sum(dim=1)
        pos_labels = torch.ones(pos_logits.size(0))

        # analogous, but for "corrupted" edges
        neg_u = torch.randint(0, num_nodes, (node_1.size(0),))
        neg_v = torch.randint(0, num_nodes, (node_1.size(0),))
        neg_logits = (out[neg_u] * out[neg_v]).sum(dim=1)
        neg_labels = torch.zeros(neg_logits.size(0))

        logits = torch.cat([pos_logits, neg_logits], dim=0)
        labels = torch.cat([pos_labels, neg_labels], dim=0)

        loss = bce_loss(logits, labels)
        return loss

    model = GCN(hidden_channels=32)
    print(model,file=f)
    print('N. of weights:',sum(p.numel() for p in model.parameters()),file=f)

    alpha = 0.5
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=5e-4)

    def train():
        model.train()
        optimizer.zero_grad() 
        out = model(data.x, data.edge_index)
        supervised_loss = criterion(out[data.train_mask], data.y[data.train_mask])
        unsupervised_loss = reconstruced_loss(out, data.edge_index, data.num_nodes)
        loss = supervised_loss+alpha*unsupervised_loss
        loss.backward()
        optimizer.step()
        return loss

    prev_loss = train()
    for epoch in range(1, 10000):
        loss = train()

        if epoch%20==0:
            print(f'Epoch: {epoch:03d}, Loss: {loss:.4f}',file=f)
            if abs(((loss-prev_loss)/loss))<0.01:
                break

    model.eval()
    out = model(data.x, data.edge_index)
    pred = out.argmax(dim=1)  

    # ----- check results -----

    print("\t train test: "+ str(compute_metrics(pred[data.train_mask], data.y[data.train_mask]))+"\n",file=f)
    
    test_results = df_metrics(predictions = pred[data.train_mask],
                              labels = data.y[data.train_mask], 
                              feature_name = "GCN",
                              main_df = df_results,
                              data_merge_type = data_merge_type, 
                              dataset_name = dataset_name)
    

    print("\t test: "+ str(test_results[0])+"\n", file=f)

    df_results = test_results[1]
    f.close()

    logits = model(data.x, data.edge_index).detach().cpu().numpy()
    pos = PCA(2).fit_transform(logits)
    y = data.y.cpu().numpy()
    labeled_mask = (data.train_mask | data.val_mask | data.test_mask).cpu().numpy()
    pos_labeled = pos[labeled_mask]
    y_labeled = y[labeled_mask]
    for annotation in np.unique(y_labeled[y_labeled != -1]):
        mask = (y_labeled == annotation)
        label = le.inverse_transform([annotation])[0]
        plt.scatter(pos_labeled[mask,0], pos_labeled[mask,1], s=20, label=str(label))
    
    plt.legend()
    plt.savefig(f"plots/GCN_results/{dataset}.png")
    plt.close()


df_results.to_csv('results/GCN/df_results.csv.gz', index=False)
