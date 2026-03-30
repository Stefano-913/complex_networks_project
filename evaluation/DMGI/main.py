import numpy as np
import pandas as pd
np.random.seed(0)
import torch
torch.autograd.set_detect_anomaly(True)
torch.manual_seed(0)
torch.cuda.manual_seed_all(0)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
import argparse
from convert_graph_format import is_file_present, convert_graph_format

def parse_args():
    # input arguments
    parser = argparse.ArgumentParser(description='DMGI')

    parser.add_argument('--embedder', nargs='?', default='DMGI')
    parser.add_argument('--dataset', nargs='?', default='vacc')
    parser.add_argument('--metapaths', nargs='?', default='MAM,MDM')
    parser.add_argument('--nb_epochs', type=int, default=10000)
    parser.add_argument('--hid_units', type=int, default=128)
    parser.add_argument('--lr', type = float, default = 0.005)
    parser.add_argument('--l2_coef', type=float, default=0.0001)
    parser.add_argument('--drop_prob', type=float, default=0.02)
    parser.add_argument('--reg_coef', type=float, default=0.001)
    parser.add_argument('--sup_coef', type=float, default=0.1)
    parser.add_argument('--sc', type=float, default=3.0, help='GCN self connection')
    parser.add_argument('--margin', type=float, default=0.1)
    parser.add_argument('--gpu_num', type=int, default=0)
    parser.add_argument('--patience', type=int, default=40)
    parser.add_argument('--nheads', type=int, default=1)
    parser.add_argument('--activation', nargs='?', default='relu')
    parser.add_argument('--isSemi', action='store_true', default=False)
    parser.add_argument('--isBias', action='store_true', default=False)
    parser.add_argument('--isAttn', action='store_true', default=False)

    return parser.parse_known_args()

def printConfig(args):
    args_names = []
    args_vals = []
    for arg in vars(args):
        args_names.append(arg)
        args_vals.append(getattr(args, arg))
    print(args_names)
    print(args_vals)


graphs = ["graphs/multi_union/features/network_vacc_zan.gml",
          "graphs/multi_union/features/network_vacc_immigr.gml",
          "graphs/multi_union/features/network_zan_immigr.gml",
          
          "graphs/multi_inter/features/network_vacc_zan.gml",
          "graphs/multi_inter/features/network_vacc_immigr.gml",
          "graphs/multi_inter/features/network_zan_immigr.gml",]

datasets = ["uni_vacc_zan",
            "uni_vacc_immigr",
            "uni_zan_immigr",
            
            "inter_vacc_zan",
            "inter_vacc_immigr",
            "inter_zan_immigr"]

df_details=[("union","vacc-zan"),
            ("union","vacc-immigr"),         
            ("union","zan-immigr"),

            ("inter","vacc-zan"),
            ("inter","vacc-immigr"),
            ("inter","zan-immigr")]


def main():
    args, unknown = parse_args()

    df_results = pd.DataFrame()
    for graph, dataset, (data_merge_type,dataset_name) in zip(graphs,datasets, df_details):
        
        f = open("results/DMGI/"+dataset+".txt", "w", encoding="utf-8")
        print("model arguments:",args,file=f)
        if not is_file_present(dataset_name=dataset):
            convert_graph_format(graph=graph, dataset_name=dataset)

        args.dataset=dataset

        if args.embedder == 'DMGI':
            from models import DMGI
            embedder = DMGI(args)
        elif args.embedder == 'DGI':
            from models import DGI
            embedder = DGI(args)

        embedder.df_results=df_results
        embedder.training(data_merge_type=data_merge_type, dataset_name=dataset_name)

        print(embedder.df_results[0], file=f)
        df_results=embedder.df_results[1]

        print(embedder.conf_matrix,file=f)
        

        f.close()

    df_results.to_csv('results/DMGI/df_results.csv.gz', index=False)

if __name__ == '__main__':
    main()
