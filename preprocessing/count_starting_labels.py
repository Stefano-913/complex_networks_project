import networkx as nx
import pandas as pd

G_vax = nx.read_gml("graphs/standalone/cleaned/network_vaccine.gml")

print("-----\tvaccines\t-----")
counting_provax = len([x for x,y in G_vax.nodes(data=True) if y.get('user_annotation') == "ProVax"   and not pd.isna(y.get('user_annotation'))])
counting_neutral = len([x for x,y in G_vax.nodes(data=True) if y.get('user_annotation') == "Neutral" and not pd.isna(y.get('user_annotation'))])
counting_antivax = len([x for x,y in G_vax.nodes(data=True) if y.get('user_annotation') == "AntiVax" and not pd.isna(y.get('user_annotation'))])
print("Provax users",counting_provax)
print("Neutral users",counting_neutral)
print("Antivax users",counting_antivax)
print("Total",counting_provax+counting_neutral+counting_antivax)


G = nx.read_gml("graphs/standalone/cleaned/network_ddlzan.gml")

print("-----\tddlzan\t-----")
counting_provax = len([x for x,y in G.nodes(data=True) if y.get('user_annotation') == "ProVax"   and not pd.isna(y.get('user_annotation'))])
counting_neutral = len([x for x,y in G.nodes(data=True) if y.get('user_annotation') == "Neutral" and not pd.isna(y.get('user_annotation'))])
counting_antivax = len([x for x,y in G.nodes(data=True) if y.get('user_annotation') == "AntiVax" and not pd.isna(y.get('user_annotation'))])
print("Provax users",counting_provax)
print("Neutral users",counting_neutral)
print("Antivax users",counting_antivax)
print("Total",counting_provax+counting_neutral+counting_antivax)


G = nx.read_gml("graphs/standalone/cleaned/network_immigraz.gml")

print("-----\timmigraz\t-----")
counting_provax = len([x for x,y in G.nodes(data=True) if y.get('user_annotation') == "ProVax"   and not pd.isna(y.get('user_annotation'))])
counting_neutral = len([x for x,y in G.nodes(data=True) if y.get('user_annotation') == "Neutral" and not pd.isna(y.get('user_annotation'))])
counting_antivax = len([x for x,y in G.nodes(data=True) if y.get('user_annotation') == "AntiVax" and not pd.isna(y.get('user_annotation'))])
print("Provax users",counting_provax)
print("Neutral users",counting_neutral)
print("Antivax users",counting_antivax)
print("Total",counting_provax+counting_neutral+counting_antivax)