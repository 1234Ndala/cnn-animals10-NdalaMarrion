# CNN entraîné de zéro vs transfert d'apprentissage — Animals-10

Devoir du Master IA (cohorte de mars) · Marrion Ndala

> **Vidéo de présentation :** [regarder la vidéo (Google Vids)](https://docs.google.com/videos/d/1-JyAR_KiJiz5NibbI6QQOdeQN9w1Fz7mQLqYJ9yRods/play?usp=sharing)

## 1. Objectif

Comparer, sur les **dix classes** du corpus Animals-10, un CNN entraîné de zéro et un modèle
préentraîné (ResNet-18) adapté par transfert d'apprentissage. On compare leur convergence, leurs
performances par classe et leur coût d'entraînement, avec deux optimiseurs (SGD et Adam) par famille.

## 2. Environnement

| Élément | Valeur |
|---|---|
| Plateforme | Google Colab, GPU **Tesla T4** |
| Python | 3.13 |
| PyTorch / Torchvision | 2.14.1+cu130 / 0.29.1+cu130 |
| Autres | numpy, pandas, matplotlib, Pillow, scikit-learn, kagglehub (`requirements.txt`) |

Les versions exactes sont affichées par la première cellule de code du notebook.

## 3. Données

- **Source :** [Animals-10](https://www.kaggle.com/datasets/alessiocorrado99/animals10) (Kaggle, `alessiocorrado99/animals10`), version publiée sur Kaggle au 20 décembre 2026. kagglehub a servi le dataset depuis le cache de Colab, qui n'indique pas de numéro de version : `artifacts/dataset_info.json` indique donc « version inconnue ».
- **Organisation :** dossier `raw-img/` avec un sous-dossier par classe (noms en italien) : `cane` (chien), `cavallo` (cheval), `elefante` (éléphant), `farfalla` (papillon), `gallina` (poule), `gatto` (chat), `mucca` (vache), `pecora` (mouton), `ragno` (araignée), `scoiattolo` (écureuil). La correspondance classe ↔ indice est dans `artifacts/class_to_idx.json`.
- **Téléchargement :** automatique dans le notebook avec `kagglehub.dataset_download('alessiocorrado99/animals10')`. Vous pouvez aussi placer le dossier dans `data/raw-img/` ou indiquer son chemin avec la variable d'environnement `ANIMALS10_ROOT`. Les données ne sont pas versionnées.
- **Effectifs :** 26 179 images, de 1 446 (éléphant) à 4 863 (chien), soit un déséquilibre de 3,4 environ.
- **Qualité :** les tailles d'image vont de 57 px à 6 720 px (médiane 300 × 225 px). 51 images ne sont pas en RVB (49 RGBA, 1 en niveaux de gris, 1 CMYK) et sont converties en RVB. Le contrôle par empreinte MD5 n'a trouvé **aucun doublon exact** ni aucune image illisible, donc aucune exclusion (`artifacts/exclusions.csv` est vide). En revanche, l'analyse des erreurs montre des **étiquettes fausses** (par exemple des poules dans le dossier `mucca`) et des images hors classes (une libellule dans `farfalla`).

## 4. Protocole

- **Partitions :** stratifiées 70 / 15 / 15 (train / validation / test), graine **42**, sauvegardées dans `artifacts/split.csv`. Les mêmes partitions servent pour toutes les expériences. Si `split.csv` existe, le notebook le relit.
- **Prétraitement :** images en **160 × 160** pour les deux familles, normalisation ImageNet.
  - Train : `RandomResizedCrop(160, scale=(0.6, 1))`, retournement horizontal, `ColorJitter(0.2, 0.2, 0.2)`.
  - Validation / test : `Resize(184)` + `CenterCrop(160)` (déterministe).
- **Budget commun :** 10 époques maximum, arrêt anticipé après 3 époques sans amélioration du F1 macro de validation, batch de 64, scheduler cosinus, précision mixte (AMP) sur GPU. En pratique, l'arrêt anticipé ne s'est jamais déclenché : les quatre expériences ont atteint leur meilleur score à la 10e époque.
- **Le test** ne sert ni au réglage des hyperparamètres, ni au choix du modèle ou de l'époque.

## 5. Modèles

**A — CNN de zéro** (~1,18 M paramètres) : 4 blocs `[Conv3×3 → BatchNorm → ReLU] ×2 → MaxPool` (32, 64, 128, 256 canaux), `Dropout2d(0.1)` à la fin des deux derniers blocs, *global average pooling*, `Dropout(0.5)` et une couche linéaire à 10 logits. Initialisation de Kaiming. La BatchNorm suit chaque convolution pour stabiliser l'apprentissage. Le Dropout est placé surtout dans la tête, où le risque de surapprentissage est le plus fort.

**B — Transfert ResNet-18** : poids `torchvision.models.ResNet18_Weights.IMAGENET1K_V1`. La tête est remplacée par `Dropout(0.3) → Linear(512, 10)`. Fine-tuning partiel : `conv1` à `layer3` sont gelés, `layer4` et la tête sont entraînés (~8,4 M paramètres entraînables sur 11,2 M). Les BatchNorm des couches gelées restent en mode `eval()` pendant l'entraînement pour conserver leurs statistiques ImageNet.

Les deux réseaux produisent 10 logits. On utilise `CrossEntropyLoss`, sans Softmax avant la perte, et la prédiction est l'argmax des logits.

## 6. Lancer les expériences

**Sur Google Colab (recommandé)**
1. Ouvrir `notebook.ipynb` dans Colab (Fichier > Importer le notebook).
2. Exécution > Modifier le type d'exécution > **GPU T4**.
3. Exécution > **Tout exécuter**. Autoriser l'accès à Google Drive quand la fenêtre apparaît.

Le notebook télécharge les données, crée les partitions et lance les 4 expériences dans l'ordre :

| Exp. | Famille | Optimiseur | LR initial | Weight decay |
|---|---|---|---|---|
| A1 | CNN de zéro | SGD (momentum 0.9, Nesterov) | 0.05 | 5e-4 |
| A2 | CNN de zéro | Adam | 1e-3 | 1e-5 |
| B1 | Transfert ResNet-18 | SGD (momentum 0.9, Nesterov) | 0.01 | 5e-4 |
| B2 | Transfert ResNet-18 | Adam | 1e-4 | 1e-5 |

Chaque expérience repart d'un modèle et d'un optimiseur neufs. Les résultats et checkpoints sont écrits dans `MyDrive/cnn-animals10/`. Si la session se coupe, relancer *Tout exécuter* : les expériences déjà terminées sont rechargées au lieu d'être réentraînées.

**En local** : `pip install -r requirements.txt`, puis `jupyter notebook notebook.ipynb` et exécuter toutes les cellules. Le paramètre `DEBUG = True` (cellule de configuration) lance un essai rapide sur un petit sous-ensemble fixe ; ses résultats vont dans `results_debug/` et ne sont pas rapportés.

## 7. Sélection et évaluation finale

Pour chaque expérience, le meilleur checkpoint est sauvegardé selon le **F1 macro de validation** dans `checkpoints/<exp>.pt`. Il contient le `state_dict`, la configuration, l'époque, le score de validation, `class_to_idx` et le prétraitement. Pour chaque famille, on retient l'expérience au meilleur F1 macro de validation. Les deux checkpoints sont rechargés (`load_checkpoint` dans la section 9 du notebook) et évalués une seule fois sur les mêmes images de test. Les checkpoints ne sont pas versionnés : relancer le notebook les régénère.

## 8. Résultats

### Expériences (validation)

| Exp. | Famille | Optimiseur | Paramètres entraînables | Meilleure époque | F1 macro val | Durée (min) |
|---|---|---|---:|---:|---:|---:|
| A1 | CNN de zéro | SGD | 1 175 786 | 10 | 0,732 | 16,4 |
| A2 | CNN de zéro | Adam | 1 175 786 | 10 | **0,734** | 16,0 |
| B1 | ResNet-18 | SGD | 8 398 858 | 10 | **0,969** | 15,3 |
| B2 | ResNet-18 | Adam | 8 398 858 | 10 | 0,965 | 15,3 |

Modèles retenus sur la validation : **A2** pour le CNN de zéro et **B1** pour le transfert.

Source : `results/experiments_summary.csv`. Historiques par époque : `results/history_<exp>.csv`.

### Test final des deux modèles retenus

| Modèle | Loss | Accuracy | Précision macro | Rappel macro | F1 macro |
|---|---:|---:|---:|---:|---:|
| A2 — CNN de zéro, Adam | 0,729 | 0,764 | 0,755 | 0,729 | 0,739 |
| B1 — ResNet-18, SGD | 0,119 | 0,968 | 0,964 | 0,963 | **0,964** |

F1 par classe sur le test :

| Classe | Effectif | F1 A2 | F1 B1 |
|---|---:|---:|---:|
| Chien | 730 | 0,736 | 0,972 |
| Cheval | 393 | 0,732 | 0,966 |
| Éléphant | 217 | 0,766 | 0,967 |
| Papillon | 317 | 0,846 | 0,976 |
| Poule | 465 | 0,824 | 0,972 |
| Chat | 250 | 0,613 | 0,958 |
| Vache | 280 | 0,606 | 0,936 |
| Mouton | 273 | 0,690 | 0,933 |
| Araignée | 723 | 0,892 | 0,987 |
| Écureuil | 279 | 0,686 | 0,971 |

Source : `results/test_metrics.csv`. Métriques par classe : `results/test_per_class.csv`.

### Figures

- Courbes train / validation : `results/curves_all.png` (les métriques de train sont mesurées avec augmentation et Dropout actif)
- Matrices de confusion : `results/confusion_matrices.png`
- Erreurs les plus confiantes : `results/errors_<exp>.png` et `.csv`

![Courbes](results/curves_all.png)
![Matrices de confusion](results/confusion_matrices.png)

## 9. Analyse

Le détail est aussi dans la section 10 du notebook.

### Convergence

**Observations.** Le transfert converge presque immédiatement : B1 atteint un F1 macro de validation de 0,932 dès la 1re époque, et B2 de 0,946. Les deux dépassent 0,95 dès la 2e époque, puis ne gagnent plus que 1 à 2 points. Le CNN de zéro part de 0,23 (A1) et 0,26 (A2) et progresse régulièrement jusqu'à 0,73 à la 10e époque. Pour les quatre expériences, la meilleure époque est la dernière : l'arrêt anticipé (patience 3) ne s'est jamais déclenché. Les courbes du CNN de zéro montent encore à la fin : **il n'avait pas fini de converger** avec 10 époques. Les dernières époques gagnent beaucoup (A1 passe de 0,600 à 0,732 entre les époques 8 et 10), au moment où le scheduler cosinus réduit fortement le learning rate.

**Hypothèse.** Les caractéristiques apprises sur ImageNet (qui contient déjà de nombreux animaux) sont directement réutilisables : il suffit d'adapter `layer4` et la tête. Le CNN de zéro doit tout apprendre à partir de 18 325 images seulement, ce qui demande beaucoup plus d'époques.

### Surapprentissage

**Observations.** Pour le CNN de zéro, les métriques de train sont **inférieures** à celles de validation (F1 0,684 en train contre 0,734 en validation pour A2). C'est normal : le train est mesuré avec l'augmentation et avec le Dropout actif, ce qui le rend plus difficile que la validation. Il n'y a donc aucun signe de surapprentissage, mais plutôt du sous-apprentissage. Pour le transfert, le train atteint un F1 de 0,994 contre 0,969 en validation (écart de 2,5 points). La loss de validation de B1 reste stable autour de 0,14 de l'époque 3 à l'époque 10, sans remonter. Il y a donc un léger surapprentissage, mais il ne dégrade pas la validation.

### Classes difficiles

**Observations.** Pour A2, les classes les plus faibles en F1 sur le test sont **Vache (0,61), Chat (0,61), Écureuil (0,69) et Mouton (0,69)**. La matrice de confusion montre que les chats sont souvent pris pour des chiens (66 sur 250) ou des écureuils (34), et que les vaches sont confondues avec les chiens (45), les chevaux (32) et les moutons (30). Pour B1, toutes les classes dépassent 0,93 en F1. Les plus faibles restent **Mouton (0,933) et Vache (0,936)**, avec 11 vaches prédites « mouton ». Les autres confusions notables sont 8 papillons prédits « araignée ».

**Hypothèse.** Les grands animaux de ferme (vache, cheval, mouton) partagent le même contexte (prairie, enclos) et des silhouettes proches, surtout de loin. Un CNN peu entraîné s'appuie davantage sur le fond et la texture que sur la forme de l'animal. Les classes les plus représentées (Chien, Araignée) attirent aussi les erreurs du CNN de zéro, ce qui est cohérent avec le déséquilibre du corpus (rapport 3,4).

### Erreurs commentées

Erreurs les plus confiantes sur le test (figures `results/errors_A2.png` et `results/errors_B1.png`) :

1. **B1, vraie « Vache », prédite « Poule » (confiance 1,00).** L'image ne montre que des poules. C'est une **erreur d'étiquette** du corpus, et le modèle a raison. A2 fait la même « erreur » sur cette image.
2. **B1, vraie « Écureuil », prédite « Chien » (1,00).** L'image montre un yorkshire terrier : encore une **étiquette erronée**.
3. **B1, vraie « Papillon », prédite « Araignée » (1,00).** L'image montre une **libellule**, qui n'appartient à aucune des dix classes. Le modèle doit pourtant choisir une classe, et prend celle des petits arthropodes aux pattes fines.
4. **B1, vraie « Cheval », prédite « Vache » (1,00).** Scène de rodéo avec **un cheval et une vache** : l'image contient deux classes, alors que la tâche n'en accepte qu'une. La vache est au premier plan.
5. **B1, vraie « Vache », prédite « Mouton » (1,00).** Une vache Highland, au **pelage long et laineux**, derrière un grillage et avec un filigrane : visuellement proche d'un mouton.
6. **B1, vraie « Cheval », prédite « Mouton » (0,99).** Animaux **petits et lointains** dans un pré ; après le redimensionnement en 160 px, ils ne font plus que quelques pixels.
7. **A2, vraie « Chat », prédite « Araignée » (1,00).** Un chat sur un fond noir couvert de points lumineux : le CNN de zéro semble réagir à la **texture du fond** plutôt qu'à la forme du chat.
8. **A2, vraie « Chien », prédite « Poule » (0,99).** Deux chihuahuas **déguisés**, devant un décor très coloré.

Au moins 4 des 10 erreurs les plus confiantes de B1 sont des **étiquettes fausses** : vache prédite poule, écureuil prédit chien, et deux images de mucca qui montrent en fait des moutons ou un cheval. La performance réelle de B1 est donc probablement un peu sous-estimée.

### Effet de l'optimiseur

**Observations.** Pour le CNN de zéro, SGD (A1, LR 0,05) et Adam (A2, LR 1e-3) arrivent au même score (0,732 contre 0,734). La courbe d'A1 est cependant plus irrégulière : le F1 de validation baisse aux époques 2, 5 et 8. Celle d'A2 est plus régulière. Pour le transfert, Adam (B2) démarre plus vite (0,946 contre 0,932 à la 1re époque), mais SGD (B1) finit légèrement devant (0,969 contre 0,965). **Ces écarts de 0,2 à 0,4 point ne sont pas significatifs** avec une seule graine.

**Hypothèse.** Le learning rate élevé de SGD rend A1 instable au début, puis le scheduler cosinus le stabilise. Le choix de l'optimiseur compte beaucoup moins que le choix de la famille de modèles (22,5 points d'écart sur le test).

### Compromis performance / coût

**Observations.** Les quatre entraînements durent presque le même temps (15 à 16 minutes, soit environ 95 s par époque), alors que ResNet-18 entraîne 7 fois plus de paramètres (8,4 M contre 1,2 M) et en a 11,2 M au total. Le transfert donne +22,5 points de F1 macro sur le test, pour le même temps d'entraînement.

**Hypothèse.** Sur Colab, le goulot d'étranglement est probablement le chargement et le décodage des JPEG par le CPU (2 cœurs), pas le calcul sur le GPU. À coût égal, le transfert est donc clairement le meilleur choix. Le CNN de zéro garde l'avantage d'être 10 fois plus petit à stocker et à déployer.

### Validation vs test

Les scores de test sont très proches de ceux de validation : A2 passe de 0,734 à 0,739 et B1 de 0,969 à 0,964. Avec environ 3 900 images par partition, l'incertitude sur l'accuracy est de l'ordre de ±0,5 point pour B1 et de ±1,3 point pour A2 (intervalle à 95 %). Ces écarts restent donc dans le bruit. Le test confirme le classement obtenu en validation, et le modèle n'a pas été choisi « par chance » sur la validation.

## 10. Limites et améliorations

- **Une seule graine** par expérience : les petites différences (SGD contre Adam) ne sont pas concluantes.
- **Le CNN de zéro n'a pas convergé** en 10 époques : le budget commun le désavantage, et son score est une borne basse.
- La recherche de learning rate se limite à une valeur standard par optimiseur, avec un scheduler cosinus.
- Images en 160 px, alors que ResNet-18 a été préentraîné en 224 px.
- Le corpus contient des **étiquettes fausses** et des images hors classes (libellule), ce qui plafonne les scores mesurés.
- Le contrôle qualité n'a trouvé **aucun doublon exact** (MD5) ni aucune image illisible, mais il ne détecte pas les quasi-doublons (même photo redimensionnée).

### Pistes d'amélioration

1. Entraîner le CNN de zéro plus longtemps (30 époques ou plus) et lui ajouter des connexions résiduelles.
2. Répéter chaque expérience avec 3 à 5 graines et rapporter la moyenne et l'écart-type.
3. Fine-tuning complet de ResNet-18 avec des learning rates plus faibles pour les premières couches, et images en 224 px.
4. Nettoyer les étiquettes : relire les erreurs les plus confiantes du modèle B1 et corriger ou retirer les images mal étiquetées.
5. Pondérer la loss par classe, ou suréchantillonner les classes rares, pour réduire l'effet du déséquilibre.

## Structure du dépôt

```text
cnn-animals10-NdalaMarrion/
├── notebook.ipynb
├── README.md
├── requirements.txt
├── .gitignore
├── artifacts/        # split.csv, class_to_idx.json, dataset_info.json, exclusions.csv
└── results/          # historiques CSV, tableaux, figures
```
