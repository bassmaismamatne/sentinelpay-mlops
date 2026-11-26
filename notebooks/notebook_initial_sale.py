# ============================================================
#  Notebook initial "sale" - point de depart du TP
#  Objectif : ce code FONCTIONNE mais accumule les mauvaises
#  pratiques. Votre travail en Partie 1 est de le diagnostiquer
#  puis de le reecrire proprement.
#  NE PAS reutiliser tel quel.
# ============================================================

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Chargement
data = pd.read_csv("data/creditcard.csv")

# Mise a l'echelle de TOUTES les donnees (avant la separation !)
scaler = StandardScaler()
data[["Amount", "Time"]] = scaler.fit_transform(data[["Amount", "Time"]])

X = data.drop("Class", axis=1)
y = data["Class"]

# Separation sans graine fixee
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

# Entrainement
model = LogisticRegression()
model.fit(X_train, y_train)

# Evaluation : accuracy uniquement
pred = model.predict(X_test)
print("Accuracy :", accuracy_score(y_test, pred))
# => l'accuracy est tres elevee... mais est-ce un bon modele pour de la fraude ?
