import matplotlib.pyplot as plt
import pandas as pd
import json


with open("preprocessing/ann_monitoring.json", 'r', encoding='utf-8') as json_file:
    ann_monitoring = json.load(json_file)

df = pd.DataFrame(ann_monitoring)

df['pro'] = pd.to_numeric(df['pro'])
df['neut'] = pd.to_numeric(df['neut'])
df['anti'] = pd.to_numeric(df['anti'])

datasets = ["vaccine","ddlzan","immigraz"]
titles = ["vaccine","ddlzan","immigration"]

for dataset, title in zip(datasets, titles):
    subset = df[df['dataset'] == dataset].set_index('func_name')[['pro', 'neut', 'anti']]
    ax = subset.plot(kind='line', stacked=False)

    positions = range(len(subset.index))
    for position in positions:
        ax.axvline(x=position, color='gray', linestyle='--', linewidth=0.5, alpha=0.7)

    plt.title(f'Annotations in {title} dataset')

    ax.set_xticks(range(len(subset.index)))
    ax.set_xticklabels(subset.index, rotation=15, fontsize=9, ha='center')
    plt.xticks(fontsize=9,rotation=5, ha='center')

    plt.xlabel('')
    plt.ylabel('Count')
    plt.legend( loc='right')
    plt.tight_layout()

plt.show()