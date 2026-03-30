import networkx as nx
import igraph as ig
import leidenalg as la

# ----- leiden partitioning in communities -----
def leiden_partitioning(df, g, G_undir):
    if G_undir.is_directed()==True:
        G_undir=G_undir.to_undirected()

    partition = la.find_partition(g, la.ModularityVertexPartition)

    cumulative_members=0
    communities=[]
    for community in partition:
        if cumulative_members < 0.90 * len(G_undir.nodes()):
            communities_correct_names = list(g.vs[element]["name"] for element in community)
            communities.append(communities_correct_names)
            cumulative_members+=len(community)

    print("number of communities",len(communities))
    print("members included in the communities", cumulative_members, "over",len(G_undir.nodes()))

    df["norm_leiden"]=[[] for _ in range(len(df))]
    print("Graph is connected", nx.is_connected(G_undir))
    for user_id in df["user.id"].astype(int):
        if user_id not in G_undir:
                continue
        
        user_neighbours = set(G_undir[user_id])
        index = df.index[df["user.id"].astype(int) == user_id][0]

        for community in communities:
            community_partecipation = len(user_neighbours & set(community))/len(user_neighbours)
            df.loc[index,"norm_leiden"].append(community_partecipation)
    return df


# ----- label propagation -----
def label_propagation(df, g, G_undir):
    if G_undir.is_directed()==True:
        G_undir=G_undir.to_undirected()

    partition = g.community_label_propagation(weights="weight")

    cumulative_members=0
    communities=[]
    for community in partition:
        if cumulative_members < 0.90 * len(G_undir.nodes()):
            communities_correct_names = list(g.vs[element]["name"] for element in community)
            communities.append(communities_correct_names)
            cumulative_members+=len(community)

    print("number of communities",len(communities))
    print("members included in the communities", cumulative_members, "over",len(G_undir.nodes()))

    df["norm_label"]=[[] for _ in range(len(df))]

    for user_id in df["user.id"].astype(int):
        if user_id not in G_undir:
                continue
        
        user_neighbours = set(G_undir[user_id])
        index = df.index[df["user.id"].astype(int) == user_id][0]

        for community in communities:
            community_partecipation = len(user_neighbours & set(community))/len(user_neighbours)
            df.loc[index,"norm_label"].append(community_partecipation)
    return df

ig_funcs_list = {}
local_items = dict(locals())
for key, value in local_items.items():
    if callable(value) and value.__module__ == __name__:
        ig_funcs_list=dict(ig_funcs_list,**{key: value})
