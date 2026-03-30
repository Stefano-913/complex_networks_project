import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

df=pd.read_csv(filepath_or_buffer='dataframes/standalone/features/df_vaccine.csv.gz', compression='gzip', header=0, 
               dtype=dict({"user.id":int,
                      "retweeted_status.user.id":str, 
                      "user_annotation":str}))

plt.figure(figsize=(6,4))
plt.hist(df["node2vec"].dropna(), bins=11, range=(-5, 5), color="#2b7cff", edgecolor="k", alpha=0.8)
plt.xlabel("Score")
plt.ylabel("Count")
plt.title('Node2Vec score distribution in "vaccine" dataset')
plt.grid(axis="y", alpha=0.25)
plt.show()


bins = np.linspace(-5, 5, 11)
label_list = ["AntiVax","Neutral","ProVax"]
data = [df.loc[df["user_annotation"] == label, "node2vec"].dropna() for label in label_list]

plt.hist(data, bins=bins, range=(-5, 5), stacked=True, label=label_list)
plt.xlim(-5, 5)
plt.xlabel("Score")
plt.ylabel("Count")
plt.title('Node2Vec score distribution in "vaccine" dataset by class')
plt.legend(title="Classes")
plt.grid(axis="y", alpha=0.2)
plt.show()

plt.close()
