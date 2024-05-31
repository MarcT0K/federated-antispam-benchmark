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
- [Done] Modèle NB
- Modèle fédéré

# Comparaison en centralisé

- NB sur mots bruts vs. NB + stemming
- NB + stemming vs. NB + stemming + hashing
- NB + stemming + hashing vs. NB + stemming + multilingue hashing

# Comparaison centralisé vs. fédéré

- SMS spam dataset (séparation du dataset uniformément aléatoire)
- Enron spam dataset (séparation basée sur les boites mails)
- Multilingual (séparation uniforme mais avec une proportion différente de chaque langue entre les clients)