# Datasets

- [Done] Ajouter SMS spam dataset
- [Done] Ajouter Enron spam dataset: http://nlp.cs.aueb.gr/software_and_datasets/Enron-Spam/index.html
- [Done] Ajouter multilingual dataset
- [Done] Ajouter Twitter dataset
- [Done] Ajouter MLMA dataset: https://huggingface.co/datasets/nedjmaou/MLMA_hate_speech
  
# Implémentation

- [Done] Word stemming
- [Done] Hashing trick
- [Done] Multilingual hashing trick
- [Done] Modèle Multinomial NB
- [Done] Refactor and rename handmade models
- [Done] Parallelize
- [Done] Modèle fédéré

# Comparaison en centralisé

- [Done] NB sur mots bruts vs. NB + stemming
- [Done] NB + stemming vs. NB + stemming + hashing
- NB + stemming + hashing vs. NB + stemming + multilingue hashing
- NB on sliding window
- NB avec hashing vs. NB avec signed hashing

# Comparaison centralisé vs. fédéré

- [Done] SMS spam dataset (séparation du dataset uniformément aléatoire)
- Enron spam dataset (séparation basée sur les boites mails)
- Multilingual (séparation uniforme mais avec une proportion différente de chaque langue entre les clients)
- Comparaison basée sur le niveau de privacy (None, Fédéré simple, Fédéré avec hashing, Fédéré avec shuffling-based agg, Fédéré Shuffle DP)
- Comparaison basée sur la personalization

# Inférence optimisée

  