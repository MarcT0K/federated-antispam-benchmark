mkdir data
cd data

# Requirements
# sudo apt install wget unzip

# SMS spam dataset
wget "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
unzip sms+spam+collection.zip
rm sms+spam+collection.zip
rm readme
mv SMSSpamCollection sms_spam.csv

# Multilingual SMS spam dataset

wget "https://marc.damie.eu/data/multilingual_spam_dataset.zip"
unzip "multilingual_spam_dataset.zip"
rm "multilingual_spam_dataset.zip"

# Enron spam dataset

mkdir enron
cd enron

wget "http://nlp.cs.aueb.gr/software_and_datasets/Enron-Spam/preprocessed/enron1.tar.gz"
wget "http://nlp.cs.aueb.gr/software_and_datasets/Enron-Spam/preprocessed/enron2.tar.gz"
wget "http://nlp.cs.aueb.gr/software_and_datasets/Enron-Spam/preprocessed/enron3.tar.gz"
wget "http://nlp.cs.aueb.gr/software_and_datasets/Enron-Spam/preprocessed/enron4.tar.gz"
wget "http://nlp.cs.aueb.gr/software_and_datasets/Enron-Spam/preprocessed/enron5.tar.gz"
wget "http://nlp.cs.aueb.gr/software_and_datasets/Enron-Spam/preprocessed/enron6.tar.gz"

tar -xvf "enron1.tar.gz"
tar -xvf "enron2.tar.gz"
tar -xvf "enron3.tar.gz"
tar -xvf "enron4.tar.gz"
tar -xvf "enron5.tar.gz"
tar -xvf "enron6.tar.gz"

rm enron*.tar.gz
cd ..

# Twitter spam dataset

wget "https://marc.damie.eu/data/twitter-spam.zip"
unzip "twitter-spam.zip"
rm "twitter-spam.zip"

# MLMA dataset
wget "https://github.com/HKUST-KnowComp/MLMA_hate_speech/raw/master/hate_speech_mlma.zip"
unzip "hate_speech_mlma.zip"
rm "hate_speech_mlma.zip"

