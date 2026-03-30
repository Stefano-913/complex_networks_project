import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

plt.style.use('_mpl-gallery')
matt_threshold=0.20

df_logistic=pd.read_csv('results/logistic_regression/df_results.csv.gz', compression='gzip', 
                   header=0, index_col=0)
df_gcn=pd.read_csv('results/GCN/df_results.csv.gz', compression='gzip', 
                   header=0, index_col=0)
df_dgi=pd.read_csv('results/DGI/df_results.csv.gz', compression='gzip', 
                   header=0, index_col=0)

df = pd.concat([df_logistic, df_gcn,df_dgi])
df = df.reset_index()

feature_list=['in_degree', 'out_degree', 'clustering', 'hub_value', 'authority_value',
       'degree_centrality', 'lap_cen', 'layout', 'layout_detailed', 'fa2',
       'fa2_detailed', 'norm_leiden', 'norm_label', 'node2vec', "GCN","DGI"]

df_details=[("/","vacc"),
            ("/","immigr"),
            ("/","zan"),
            
            ("union","vacc-immigr"),
            ("union","vacc-zan"),            
            ("union","zan-immigr"),

            ("inter","vacc-immigr"),
            ("inter","vacc-zan"),
            ("inter","zan-immigr")]

# create a dictionary out of df_details
accuracy_dict = {dataset_[0] : {dataset[1]:{} for dataset in df_details if dataset[0]==dataset_[0]} for dataset_ in df_details}
accuracy_err= {dataset_[0] : {dataset[1]:{} for dataset in df_details if dataset[0]==dataset_[0]} for dataset_ in df_details}

for merge, ds, feat, matt in zip(df["merge_type"], df["dataset"], df["feature"], df["accuracy"]):
    accuracy_dict[merge][ds][feat] = float(matt.split("±")[0])
    accuracy_err[merge][ds][feat] = float(matt.split("±")[1])

matthews_dict = {dataset_[0] : {dataset[1]:{} for dataset in df_details if dataset[0]==dataset_[0]} for dataset_ in df_details}
matthews_err= {dataset_[0] : {dataset[1]:{} for dataset in df_details if dataset[0]==dataset_[0]} for dataset_ in df_details}

for merge, ds, feat, matt in zip(df["merge_type"], df["dataset"], df["feature"], df["matthews"]):
    matthews_dict[merge][ds][feat] = float(matt.split("±")[0])
    matthews_err[merge][ds][feat] = float(matt.split("±")[1])

titles = ["vaccine - immigration - DDL Zan",
          "vaccine - union", "vaccine - intersection", 
          "immigration - union", "immigration - intersection",
          "DDL Zan - union", "DDL Zan - intersection"]
file_titles = ["general_comparison",
          "vaccine_union", "vaccine_intersection", 
          "immigration_union", "immigration_intersection",
          "ddlzan_union", "ddlzan_intersection"]

df_lists_compare = [[("/","vacc"),("/","immigr"), ("/","zan")],
                    
                    [("/","vacc"),("union","vacc-immigr"), ("union","vacc-zan")],
                    [("/","vacc"),("inter","vacc-immigr"), ("inter","vacc-zan")],

                    [("union","vacc-immigr"),("/","immigr"), ("union","zan-immigr")],
                    [("inter","vacc-immigr"),("/","immigr"), ("inter","zan-immigr")],

                    [("union","vacc-zan"),("union","zan-immigr"), ("/","zan")],
                    [("inter","vacc-zan"),("inter","zan-immigr"), ("/","zan")]]

color_coding = ["blue","red","green"]


for title, df_to_compare,file_title in zip(titles,df_lists_compare,file_titles):
    fig, ax = plt.subplots(figsize=(6, 4))
    fig.tight_layout(pad=5)

    valid_matthews=[]
    for (merge, dataset) in df_to_compare:
        matthew_coeffs = [matthews_dict[merge][dataset][feature] for feature in feature_list]
        valid_matthews.append([matthews > matt_threshold for matthews in matthew_coeffs])

    sig_features = [feature_list[i]
                     for i in range(len(feature_list))
                     if all(valid_m[i] for valid_m in valid_matthews)]
    
    n_feats = len(sig_features)
    x = range(n_feats)

    for (merge, dataset),color in zip(df_to_compare, color_coding):
        y = [matthews_dict[merge][dataset][feature] for feature in sig_features]
        yerr = [matthews_err[merge][dataset][feature] for feature in sig_features]

        eb = ax.errorbar(x, y, yerr, fmt='s', linewidth=2, capsize=6,
                         color=color,label=str(dataset))

        ax.set(xlim=(-1, n_feats), xticks=np.arange(0, n_feats),
               ylim=(-0.2, 0.9), yticks=np.arange(-0.2, 0.9, 0.1))

        for cap in eb[1]:
            cap.set_alpha(0.3)
        for errline in eb[2]:
            errline.set_alpha(0.3)

    ax.set_xticklabels([str(feat) for feat in sig_features],fontsize=11)
    ax.set_yticklabels([f'{t:.1f}' for t in ax.get_yticks()])
    ax.axhline(0, color='0.3', linewidth=1.5, zorder=5)
    plt.setp(ax.get_xticklabels(), rotation=30, ha='right')
    ax.legend(loc='best', fontsize=9, frameon=True)
    ax.set_title(title)

    plt.savefig(f"plots/logistic_regression/matthews/{file_title}.png")
    plt.close()
