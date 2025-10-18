#%%
import matplotlib.pyplot as plt
import pandas as pd
from sklearn import tree

from churn import predict

# %%
df = pd.read_excel("../data/dados_frutas.xlsx")
df

# %%
arvore = tree.DecisionTreeClassifier(random_state=42)

y = df['Fruta']
caracteristicas = ['Arredondada', 'Suculenta', 'Vermelha', 'Doce']
X = df[caracteristicas]

#%%
## ISSO AQUI É MACHINE LEARNING!!

arvore.fit(X,y)

# %%
arvore.predict([[0,0,0,0]])
# %%
plt.figure(dpi=400)

tree.plot_tree(arvore, 
               feature_names=caracteristicas,
               class_names=arvore.classes_,
               filled=True)
# %%
proba = arvore.predict_proba([[1,1,1,1,]])[0]

pd.Series(proba, index=arvore.classes_)
# %%
