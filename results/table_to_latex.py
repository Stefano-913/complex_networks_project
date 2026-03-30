import pandas as pd

matt_threshold=0.20

df=pd.read_csv('results/general_results_df.csv.gz', compression='gzip', 
                   header=0, index_col=0)
#df=df.drop("feature",axis=1)

significance_mask = [float(matt_coef.split("±")[0])>matt_threshold for matt_coef in df["matthews"]]
df = df[significance_mask]

#df=df.drop(["f1_scores_anti","f1_scores_neut","f1_scores_pro"],axis=1)
df=df.drop(['accuracy', 'f1_score', 'matthews'],axis=1)

df =df.to_latex()
print(df)

