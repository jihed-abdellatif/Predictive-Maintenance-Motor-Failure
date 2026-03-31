# Projet : Prédiction de Pannes Moteur (Maintenance Prédictive)
# Auteur : Jihed Abdellatif
# Objectif : Utiliser la Régression Logistique pour détecter les pannes avant qu'elles arrivent

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# 1. Création de données simulées (en vrai, on chargerait un fichier CSV)
# Ici je simule 200 moteurs avec 3 capteurs : Température, Vibration, Pression
np.random.seed(42)  # Pour avoir toujours les mêmes résultats (reproductibilité)

# Génération de 200 exemples
temperature = np.random.normal(80, 15, 200)  # Température moyenne = 80°C
vibration = np.random.normal(3, 1, 200)      # Vibration moyenne = 3 mm/s
pression = np.random.normal(10, 2, 200)      # Pression moyenne = 10 bar

# Création de la cible (y) : 1 si panne, 0 sinon
# Règle simple : Si Température > 100 OU Vibration > 5 -> Risque de panne
panne = ((temperature > 100) | (vibration > 5)).astype(int)

# 2. Créer un DataFrame (tableau) avec Pandas
data = pd.DataFrame({
    'Temperature': temperature,
    'Vibration': vibration,
    'Pression': pression,
    'Panne': panne
})

# Afficher les 5 premières lignes pour vérifier
print("Aperçu des données :")
print(data.head())
print(f"\nNombre total de pannes détectées : {panne.sum()} sur {len(panne)}")

# 3. Séparer les données en "Features" (X) et "Target" (y)
X = data[['Temperature', 'Vibration', 'Pression']]  # Les capteurs
y = data['Panne']  # Ce qu'on veut prédire

# 4. Diviser en données d'entraînement (80%) et de test (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Créer et entraîner le modèle (Régression Logistique)
model = LogisticRegression()
model.fit(X_train, y_train)

# 6. Faire des prédictions sur les données de test
predictions = model.predict(X_test)

# 7. Calculer la précision
precision = accuracy_score(y_test, predictions)
print(f"\nPrécision du modèle : {precision * 100:.2f}%")

# 8. Visualiser les résultats (Graphique simple)
plt.figure(figsize=(8, 5))
plt.scatter(X_test['Temperature'], X_test['Vibration'], c=y_test, cmap='coolwarm', alpha=0.6)
plt.xlabel('Température (°C)')
plt.ylabel('Vibration (mm/s)')
plt.title('Données Moteurs - Pannes (Rouge) vs OK (Bleu)')
plt.colorbar(label='Panne (1 = Oui, 0 = Non)')
plt.savefig('resultats_maintenance.png')  # Sauvegarde le graphique
print("Graphique sauvegardé : resultats_maintenance.png")
