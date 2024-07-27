# Federated spam filtering for the Fediverse

This document presents a "Federated" spam filtering system for the Fediverse.

## Starting point

This work builds upon the "Autospam" system deployed on Pixelfed to train spam filters. These spam filters uses historical (yet efficient) AI models: Naive Bayes. Autospam trains its AI model on the training data of the instance. Thus, each instance has a locally trained model.

While this local training already offers interesting results, we believe a federated approach could further improve this system and opens the way to other AI-assisted tasks (e.g., hate speech moderation).

## Federated Learning extension

### Overview

Federated Learning is a recent ML paradigm to train AI models in a decentralized manner: multiple "data owners" individually train a "local" model and they exchange these "local" models to build a more powerful "global" model. In the academic literature, it is particularly popular to have a "coordination server" in these protocols to assist the protocol. The figure below presents this decentralized protocol.

Note that in Federated Learning, the training data never leaves the devices where it is produced.

<img src="figures/federated_learning.png" alt="Federated Learning schema" width="70%" height="auto">

Federated Learning is compatible with most AI models from simple linear regression to complex neural networks. For complex models, the decentralized protocol often requires multiple iterations of training-then-aggregation. However, thanks to the simplicity of Naive Bayes, we can compute a perfect federated Naive Bayes in only one iteration. Thus, this federated extension only adds a small overhead compared to the existing "Autospam": upload a local model and downloading the aggregated model.

Even if the training only requires a single iteration, we should re-execute the process periodically (e.g., once a day) to include new training data gathered by the servers. In short, the Fediverse could produce one (federated) spam filtering model per day/week/month.

### Performance gain

To demonstrate the interest of Federated Learning, we performed a small benchmark on several spam datasets available online (of varying size): SMS, Enron, and Twitter. We splitted each dataset into 50 sub-datasets and trained 50 local models. Then, we aggregated these models to build a global model. Finally, we compare the average accuracy of the local models to the accuracy of the global model.

The figure below reports the results. We can draw two main conclusions. First, as already reported by Pixelfed maintainers, Naive Bayes (even in a local setup) can be very efficient. Second, Federated Learning can provide significant performance gains (e.g., > 10% on Twitter spam) for smaller or more complex datasets.

<img src="figures/fed_acc_gain.png" alt="Benchmark of the Federated spam filtering" width="50%" height="auto">

Since we have no Fediverse spam dataset available, we cannot benchmark specifically for our Fediverse usecase. A natural assumption would be to consider it similar to Twitter spam.  


## Privacy enhancement

Federated Learning already provides some valuable privacy guarantees because the training data is never shared. However, ML models themselves can leak some information. For example, a Naive Bayes model reveals which words are present in the training datasets.

Thus, we can design various strategies to enhance privacy.
We propose 3 potential privacy enhancements that can be applied either individually or all together.

### Hashing
First, the current "Autospam" creates a "dictionary" of words. In a federated learning protocol, this dictionary would be shared and could reveal some rare (and sensitive) word.

To mitigate this risk, we can hash the words and build the Naive Bayes models based on hashes instead of words. Hashes provide the following guarantee: if the hash $h$ is present in the list of hashes, the only way to find the underlying word is to bruteforce all possible words. In other words, this hashing transformation could protect extremely rare words (e.g., passwords) included involuntarily in the training set.

Hashing was also used in some ML works to improve spam filtering based on Naive Bayes: https://www.cs.cornell.edu/~kilian/papers/ceas2009-paper-11.pdf. This hashing trick then provides both privacy enhancement and new features.

Finally, hashing does not affect the accuracy of the model. It adds a small computational overhead at inference time, but we could adopt some particularly efficient hash functions (i.e., **not** SHA256) to minimize the overhead.

### Secure shuffling

In plain Federated Learning, the coordination server knows the local model of each data owner. To reduce the privacy risk, academics have proposed cryptographic protocols to only reveal the aggregated model to the coordination server. These protocols are called "secure aggregation".

However, contrary to other AI models, our spam filtering model is not suitable for classic secure aggregation protocols. Indeed, spam filtering model can be seen as "sparse" data structure (i.e., an array containing a large majority of zeros). This sparsity comes from the natural language processing (NLP).

Unfortunately, secure aggregation of sparse data is a still blind spot of cryptography literature. To bridge this gap, we propose a sparse aggregation based on a shuffler (depicted in the figure below). Instead of sending the local models directly to the coordination server, the data owner split their models into several chunks, encrypt them using the coordination server public key, and send them to a shuffling server. The shuffling server shuffles all the encrypted messages and transmits them to the server. The shuffling anonymizes the chunks (i.e., the coordination server does not know which data owner sent which chunk). Finally, the server can decrypt them and aggregate them to build the global model.

To ensure privacy, the coordination server and the shuffling server must be deployed by two independent organizations. Otherwise, there is no privacy enhancement because the coordination server could link each model to a data owner thanks to the shuffling server knowledge.

<img src="figures/federated_learning_with_shuffling.png" alt="Federated Learning scheme with shuffling" width="80%" height="auto">


This shuffling-based solution does not decrease the quality of the global model. Moreover, it is very efficient, but it is not a perfect secure aggregation because it leaks small pieces of information (e.g., number of chunks). For secure aggregation of sparse data, this protocol represents a great trade-off between privacy and efficiency.

Our figure presents a protocol based on a shuffling server, but we could obtain similar privacy guarantees if the messages are sent directly to the coordination server through the Tor network. The interest of the shuffling server is to anonymize the senders, so Tor can also fulfill this goal. However, a Tor-based solution would require additional components (e.g., anonymous credentials to authenticate the data owners). For a proof-of-concept, the shuffling server seems preferable, but Tor could be a viable solution in the future.

### Differential privacy

Differential privacy is a popular statistical framework to control information leakage in public information. It is particularly popular in Machine Learning to mitigate information leakage in ML models. Differentially private computations require adding a bit of noise during the computation to hide private information.
Differential privacy provides strong (and provable) privacy guarantees. Thus, it is a promising technique to provide privacy guarantees in our federated spam filtering.

Nevertheless, differentially private protocols has a major drawback: the added noise decreases the model accuracy. If we adopt differential privacy, we can design various techniques to minimize this noise.

## Potential features

Besides the federated extension, this benchmark highlighted other potential improvements. 

### Basic features

- **Stemming**: to avoid redundant words in the dictionary, we can stem the words to only train the models based on the word stems. Stemmers are simple deterministic programs. Open-source stemmers are available for most languages.
 
- **Outliar detection**: using the Naive Bayes model, we can easily identify words absent from the training data. Messages with unknown words are hard to classify. Thus, we can flag these "outliers", so moderators can manually classify them. This outlier detection would then be a precious tool to assist the moderators and enrich the training data in a targeted manner.

### Advanced features

- **Multi-lingual support**: the Fediverse connects users from all around the globe. Handling a large variety of languages is then a challenge for moderators. We could introduce features in the spam filter to tackle this challenge. 

- **N-grams**: the current spam filter considers the words individually to take decisions. We could improve the detection by building a model based on groups of consecutive words (i.e., n-grams). This approach could capture more subtle word structures. It could be overkill for spam filtering, but valuable for content moderation in general (e.g., to detect hate speech).

## Perspectives

Based on the forementionned elements, we can describe several directions to pursue this work:

1. **Develop and deploy a federated spam filtering**. As suggested in previous discussion with members of IFTAS, we could reuse the existing architecture of blocklists. Indeed, blocklist servers could naturally become coordination servers for the Federated Learning protocol. This proof-of-concept is necessary to validate the design before scaling it. If spam filtering is generalized on the Fediverse, we can expect adversarial behaviors from the spammers. We will need to anticipate such behaviors. For the shuffling-based protocol, I could deploy a dedicated shuffling server in my University.

2. **Extend to content moderation in general**. Spam filtering is one moderation task among many others. If the federated spam filtering works, it would be a significant incentive to assist other moderation tasks (e.g., hate speech detection). Other moderation tasks can be much more complex, so Federated Learning would be critical to have efficient AI-assisted systems.

3. **Create datasets**. Datasets often motivate researchers to study a specific application field. Spam datasets are available for emails, tweets, and SMS. It would be interesting to build a spam dataset of the Fediverse. Such a dataset could emphasize differences (or similarities) between the Fediverse and other applications. Datasets are extremely valuable for researchers and attract a lot of research attention when the dataset is of good quality. 

**If any of these tasks interests you, please contact me so we can collaborate!** I am willing to pursue this project, but I'll need collaboration within the Fediverse admin/moderator communities to succeed.