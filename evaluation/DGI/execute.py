import numpy as np
import scipy.sparse as sp
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix
from models import DGI, LogReg
from utils import process

import sys, pathlib
from metrics import compute_metrics, df_metrics
from convert_graph_format import are_files_present, convert_graph_format

graphs = ["graphs/standalone/features/network_vaccine.gml",
          "graphs/standalone/features/network_ddlzan.gml",
          "graphs/standalone/features/network_immigraz.gml",
          
          "graphs/multi_union/features/network_vacc_zan.gml",
          "graphs/multi_union/features/network_vacc_immigr.gml",
          "graphs/multi_union/features/network_zan_immigr.gml",
          
          "graphs/multi_inter/features/network_vacc_zan.gml",
          "graphs/multi_inter/features/network_vacc_immigr.gml",
          "graphs/multi_inter/features/network_zan_immigr.gml",]

datasets = ['vacc',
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

# training params
batch_size = 1
nb_epochs = 2000
patience =  60
lr = 7.5e-4
l2_coef = 1e-2
drop_prob = 0.3
hid_units = 1048
sparse = True
nonlinearity = 'prelu' 

df_results = pd.DataFrame()
for graph, dataset, (data_merge_type, dataset_name) in zip(graphs, datasets, df_details):
    if not are_files_present(dataset_name=dataset):
        convert_graph_format(graph_file=graph, dataset_name=dataset)

    f = open("results/DGI/"+dataset+".txt", "w", encoding="utf-8")

    adj, features, labels, idx_train, idx_val, idx_test = process.load_data(dataset)
    features, _ = process.preprocess_features(features)

    nb_nodes = features.shape[0]
    ft_size = features.shape[1]
    nb_classes = labels.shape[1]

    adj = process.normalize_adj(adj + sp.eye(adj.shape[0]))

    if sparse:
        sp_adj = process.sparse_mx_to_torch_sparse_tensor(adj)
    else:
        adj = (adj + sp.eye(adj.shape[0])).todense()

    features = torch.FloatTensor(features[np.newaxis])
    if not sparse:
        adj = torch.FloatTensor(adj[np.newaxis])
    labels = torch.FloatTensor(labels[np.newaxis])
    idx_train = torch.LongTensor(idx_train)
    idx_val = torch.LongTensor(idx_val)
    idx_test = torch.LongTensor(idx_test)

    model = DGI(ft_size, hid_units, nonlinearity)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=l2_coef)

    if torch.cuda.is_available():
        print('Using CUDA',file=f)
        model.cuda()
        features = features.cuda()
        if sparse:
            sp_adj = sp_adj.cuda()
        else:
            adj = adj.cuda()
        labels = labels.cuda()
        idx_train = idx_train.cuda()
        idx_val = idx_val.cuda()
        idx_test = idx_test.cuda()

    b_xent = nn.BCEWithLogitsLoss()
    xent = nn.CrossEntropyLoss()
    cnt_wait = 0
    best = 1e9
    best_t = 0

    for epoch in range(nb_epochs):
        model.train()
        optimiser.zero_grad()

        idx = np.random.permutation(nb_nodes)
        shuf_fts = features[:, idx, :]

        lbl_1 = torch.ones(batch_size, nb_nodes)
        lbl_2 = torch.zeros(batch_size, nb_nodes)
        lbl = torch.cat((lbl_1, lbl_2), 1)

        if torch.cuda.is_available():
            shuf_fts = shuf_fts.cuda()
            lbl = lbl.cuda()

        logits = model(features, shuf_fts, sp_adj if sparse else adj, sparse, None, None, None) 

        loss = b_xent(logits, lbl)

        if (epoch%50)==0:
            print('Loss:', loss, file=f)

        if loss < best:
            best = loss
            best_t = epoch
            cnt_wait = 0
            torch.save(model.state_dict(), 'best_dgi.pkl')
        else:
            cnt_wait += 1

        if cnt_wait == patience:
            print('Early stopping!',file=f)
            break

        loss.backward()
        optimiser.step()

    print('Loading {}th epoch'.format(best_t),file=f)
    model.load_state_dict(torch.load('best_dgi.pkl'))

    embeds, _ = model.embed(features, sp_adj if sparse else adj, sparse, None)
    train_embs = embeds[0, idx_train]
    val_embs = embeds[0, idx_val]
    test_embs = embeds[0, idx_test]

    train_lbls = torch.argmax(labels[0, idx_train], dim=1)
    val_lbls = torch.argmax(labels[0, idx_val], dim=1)
    test_lbls = torch.argmax(labels[0, idx_test], dim=1)

    tot = torch.zeros(1)

    if torch.cuda.is_available():
        tot = tot.cuda()

    accs = []

    for _ in range(50):
        log = LogReg(hid_units, nb_classes)
        opt = torch.optim.Adam(log.parameters(), lr=0.01, weight_decay=0.0)
        if torch.cuda.is_available():
            log.cuda()

        pat_steps = 0
        best_acc = torch.zeros(1)
        if torch.cuda.is_available():
            best_acc = best_acc.cuda()
        for _ in range(100):
            log.train()
            opt.zero_grad()

            logits = log(train_embs)
            loss = xent(logits, train_lbls)

            loss.backward()
            opt.step()

        logits = log(test_embs)
        preds = torch.argmax(logits, dim=1)
        acc = torch.sum(preds == test_lbls).float() / test_lbls.shape[0]
        accs.append(acc * 100)
        print(acc,file=f)
        tot += acc

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

    train_logits = log(train_embs)
    train_preds = torch.argmax(train_logits, dim=1)
    print("train:", compute_metrics(train_preds.cpu().numpy(), train_lbls.cpu().numpy()),file=f)

    test_preds = torch.argmax(log(test_embs), dim=1)  
    test_results = df_metrics(predictions = test_preds.cpu().numpy(),
                              labels = test_lbls.cpu().numpy(), 
                              feature_name = "DGI",
                              main_df = df_results,
                              data_merge_type = data_merge_type, 
                              dataset_name = dataset_name)
    

    print("\t test: "+ str(test_results[0])+"\n", file=f)
    conf_matrix = confusion_matrix(y_true=test_lbls.cpu().numpy(),
                                    y_pred=test_preds.cpu().numpy())
    print(conf_matrix,file=f)
    f.close()
    df_results = test_results[1]

df_results.to_csv('results/DGI/df_results.csv.gz', index=False)