# Datasets

- Ajouter SMS spam dataset
- Ajouter Enron spam dataset: http://nlp.cs.aueb.gr/software_and_datasets/Enron-Spam/index.html
- Ajouter Code ALLTAG dataset (dataset allemand): https://github.com/codealltag/CodEAlltag_pXL_GERMAN
- Ajouter Coris dataset (dataset italien): http://corpora.dslo.unibo.it/TCORIS/
- Ajouter Comere dataset (dataset français): https://repository.ortolang.fr/api/content/comere/v3.3/cmr-simuligne.html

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
- ALLTAG + Comere + Coris (séparation uniforme mais avec une proportion différente de chaque langue entre les clients)
- ALLTAG + Comere + Coris (séparation basée sur la langue)