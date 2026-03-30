import pandas as pd

from sklearn.linear_model import LogisticRegressionCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from metrics import compute_metrics, df_metrics
import ast
import re

source_features=['in_degree', 'out_degree', 'clustering', 'hub_value', 'authority_value',
       'degree_centrality', 'lap_cen', 'layout', 'layout_detailed', 'fa2',
       'fa2_detailed', 'norm_leiden', 'norm_label', 'node2vec']

source_vector_feats=['layout_detailed','fa2_detailed', 'norm_leiden', 'norm_label']

# Vector-like features need special accomodation, so I split the requested features
# into two different lists.
vector_feats = list(set(source_vector_feats).intersection(set(source_features)))
features = list(set(source_features).difference(set(source_vector_feats)))
# I chose a dictionary of lists in order to better handle the vector-like features,
# which will be included later.
features_dict = {feature: [feature] for feature in features}
feature_type_dict= {feature:float for feature in features}

# Due to different representation conventions by some features
def separate_with_commas(s):
    s = s.strip()
    body = s[1:-1].strip()
    body_fixed = re.sub(r'\s+', ', ', body)
    return ast.literal_eval("[" + body_fixed + "]")

def string_to_list(s):
    s = s.strip()
    return ast.literal_eval(s)

converters = {"layout_detailed": separate_with_commas ,"fa2_detailed": string_to_list}
converters = {k: v for k, v in converters.items() if k in vector_feats}

# ----------------------

all_results= ['vaccine.txt',
          'ddlzan.txt',
          'immigraz.txt',
          
          'union-vacc_immigr.txt',
          'union-vacc_zan.txt',
          'union-zan_immigr.txt',
          
          'inter-vacc_immigr.txt',
          'inter-vacc_zan.txt',
          'inter-zan_immigr.txt']

all_dfs= ['dataframes/standalone/features/df_vaccine.csv.gz',
          'dataframes/standalone/features/df_ddlzan.csv.gz',
          'dataframes/standalone/features/df_immigraz.csv.gz',
          
          'dataframes/multi_union/features/df_vacc_immigr.csv.gz',
          'dataframes/multi_union/features/df_vacc_zan.csv.gz',
          'dataframes/multi_union/features/df_zan_immigr.csv.gz',
          
          'dataframes/multi_inter/features/df_vacc_immigr.csv.gz',
          'dataframes/multi_inter/features/df_vacc_zan.csv.gz',
          'dataframes/multi_inter/features/df_zan_immigr.csv.gz']
          
df_details=[("/","vacc"),
            ("/","immigr"),
            ("/","zan"),
            
            ("union","vacc-immigr"),
            ("union","vacc-zan"),            
            ("union","zan-immigr"),

            ("inter","vacc-immigr"),
            ("inter","vacc-zan"),
            ("inter","zan-immigr")]

df_results = pd.DataFrame()


for dataframe, output_file, (data_merge_type, dataset_name) in zip(all_dfs, all_results, df_details):

    vector_feats = list(set(source_vector_feats).intersection(set(source_features)))
    features = list(set(source_features).difference(set(source_vector_feats)))

    features_dict = {feature: [feature] for feature in features}
    feature_type_dict= {feature:float for feature in features}
    
    # -----

    f = open("results/logistic_regression/"+output_file, "w", encoding="utf-8")
    
    print('#' * 50,"\n",dataframe,"\n",'#' * 50, file=f)
    df=pd.read_csv(filepath_or_buffer = dataframe, compression='gzip', header=0, 
                   dtype=dict({"user.id":int,
                          "retweeted_status.user.id":str, 
                          "user_annotation":str},**(feature_type_dict)), converters=converters)
    
    # For every vector-like feature, I split it into several columns in the dataframe
    # while storing the original name in a dictionary of lists (features_dict).
    # Said name is the key in the dictionary that corresponds to its original components.
    # e.g. layout = [0.5 , 0.75] gets splitted in individual features layout_1, layout_2 and
    # features_dict["layout"]=["layout_1", "layout_2"]
    
    for feature in vector_feats:
        df[feature] = df[feature].apply(lambda x: ast.literal_eval(x) if isinstance(x,str) and x.startswith('[') else x)
        expanded = pd.DataFrame(df[feature].tolist(), index=df.index).add_prefix(feature+"_")
        
        # Remove the vector-feature and add the components as individual entries
        df = df.drop(columns=[feature]).join(expanded)
        new_cols = list(expanded.columns.astype(str))
        features.extend(new_cols)
        features_dict[feature]=[new_cols]

    df = df[df["user_annotation"].notna() & df[features].notna().all(axis=1)]

    #-----
    
    # Undersampling
    annotations_count = {ann: len(df[df["user_annotation"]==ann].index) for ann in df["user_annotation"].unique()}
    lowest_occurrence = min(annotations_count.values())
    
    for ann, count in annotations_count.items():
        excess_ann = count-lowest_occurrence
        df = df.drop(df[df['user_annotation'] == ann].sample(n=excess_ann).index)
    
    # -----
    
    #https://stackoverflow.com/questions/38250710/how-to-split-data-into-3-sets-train-validation-and-test
    temp_df, test_df = train_test_split(df, test_size=0.2, random_state=0, stratify=df['user_annotation'])
    train_df, val_df = train_test_split(temp_df, test_size=0.25, random_state=0, stratify=temp_df['user_annotation'])
    
    # Rescaling the used feature
    rescale=StandardScaler()
    rescale.fit(train_df[features])
    
    train_df.loc[:, features]=rescale.transform(train_df[features])
    val_df.loc[:, features]=rescale.transform(val_df[features])
    test_df.loc[:, features]=rescale.transform(test_df[features])
    
    for feature in features_dict.keys():
        feat_components = features_dict[feature]
        feat_components = [str(c) for x in feat_components for c in (list(x) if isinstance(x,(list,tuple,pd.Index)) else [x])]
        
        print("-----",feature,"-----", file=f)
        
        clf=LogisticRegressionCV(l1_ratios=(0,),solver="saga",random_state=1, max_iter=10000, cv=5, use_legacy_attributes=False).fit(train_df[feat_components],train_df["user_annotation"].values.ravel())
        predicted_train=clf.predict(train_df[feat_components])
        predicted_val=clf.predict(val_df[feat_components])
        predicted_test=clf.predict(test_df[feat_components])

        train_df.loc[:, f'prediction_{feature}']=predicted_train
        val_df.loc[:, f'prediction_{feature}']=predicted_val
        test_df.loc[:, f'prediction_{feature}']=predicted_test

        test_results = df_metrics(predictions = test_df[f'prediction_{feature}'].to_numpy(),
                                  labels = test_df["user_annotation"].to_numpy(), 
                                  feature_name = str(feature),
                                  main_df = df_results,
                                  data_merge_type = data_merge_type, 
                                  dataset_name = dataset_name)
        
        print("\t train: "+ str(compute_metrics(train_df[f'prediction_{feature}'].to_numpy(),train_df["user_annotation"].to_numpy()))+"\n", file=f)
        print("\t val: "+ str(compute_metrics(val_df[f'prediction_{feature}'].to_numpy(),val_df["user_annotation"].to_numpy()))+"\n", file=f)
        print("\t test: "+ str(test_results[0])+"\n", file=f)
        f.flush()
        
        df_results = test_results[1]

    f.close()


df_results.to_csv('results/logistic_regression/df_results.csv.gz', index=False)