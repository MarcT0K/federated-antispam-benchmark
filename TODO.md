# Datasets

- Ajouter SMS spam dataset
- Ajouter Enron spam dataset: http://nlp.cs.aueb.gr/software_and_datasets/Enron-Spam/index.html
- Ajouter multilingual dataset
- Ajouter Twitter dataset
- Ajouter MLMA dataset: https://huggingface.co/datasets/nedjmaou/MLMA_hate_speech
  
# Implémentation

- Word stemming
- Hashing trick
- Multilingual hashing trick
- Modèle NB
- Modèle fédéré

# Comparaison en centralisé

- NB sur mots bruts vs. NB + stemming
- NB + stemming vs. NB + stemming + hashing
- NB + stemming + hashing vs. NB + stemming + multilingue hashing

# Comparaison centralisé vs. fédéré

- SMS spam dataset (séparation du dataset uniformément aléatoire)
- Enron spam dataset (séparation basée sur les boites mails)
- Multilingual (séparation uniforme mais avec une proportion différente de chaque langue entre les clients)