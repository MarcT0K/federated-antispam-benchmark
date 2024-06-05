import pandas as pd
import glob


def extract_sms_spam(path="../data/sms_spam.csv"):
    df = pd.read_csv(path, sep="\t", names=["Label", "Message"])
    df = df.reindex(columns=["Message", "Label"])
    df["Label"] = (df["Label"] == "spam").astype(int)
    return df


def extract_multilingual_sms_spam(
    lang, path="../data/multilingual_spam_dataset/multilingual_sms_spam.csv"
):
    df = pd.read_csv(
        path, names=["Label", "Message EN", "Message HI", "Message DE", "Message FR"]
    )
    if lang == "en":
        df = df.drop(["Message HI", "Message DE", "Message FR"], axis=1)
    elif lang == "hi":
        df = df.drop(["Message EN", "Message DE", "Message FR"], axis=1)
    elif lang == "de":
        df = df.drop(["Message EN", "Message HI", "Message FR"], axis=1)
    elif lang == "fr":
        df = df.drop(["Message EN", "Message HI", "Message DE"], axis=1)
    else:
        raise ValueError("Unknown language")

    df = df.set_axis(["Label", "Message"], axis=1)
    df = df.reindex(columns=["Message", "Label"])
    df["Label"] = (df["Label"] == "spam").astype(int)
    return df


def extract_twitter_spam(path="../data/twitter-spam/twitter_spam.csv"):
    df = pd.read_csv(path)
    df = df.drop(
        ["Id", "following", "followers", "actions", "is_retweet", "location"], axis=1
    )
    df = df.set_axis(["Message", "Label"], axis=1)
    df["Label"] = (df["Label"] == "Spam").astype(int)
    return df


def extract_enron_spam(choice=0, path="../data/enron"):
    if choice not in [0, 1, 2, 3, 4, 5, 6]:
        raise ValueError

    choice = str(choice)
    choice = "*" if choice == "0" else choice

    messages = []
    labels = []

    hams = glob.glob(f"{path}/enron{choice}/ham/*")
    if not hams:
        raise ValueError("Invalid path")

    for ham_path in hams:
        with open(ham_path, "r", encoding="utf-8", errors="ignore") as ham_file:
            content = ham_file.read()
            # TODO: We could filter some email headers that remain in the emails
            messages.append(content)
            labels.append(0)

    spams = glob.glob(f"{path}/enron{choice}/spam/*")
    if not spams:
        raise ValueError("Invalid path")

    for spam_path in spams:
        with open(spam_path, "r", encoding="utf-8", errors="ignore") as spam_file:
            content = spam_file.read()
            if content.startswith("Subject: "):
                content = content[9:]
            messages.append(content)
            labels.append(1)

    df = pd.DataFrame(data={"Message": messages, "Label": labels})

    return df


def extract_mlma(lang="en", path="../data/hate_speech_mlma/"):
    if lang not in ["ar", "en", "fr"]:
        raise ValueError("Unknown language")
    df = pd.read_csv(path + lang + "_dataset.csv")
    # HITId,tweet,sentiment,directness,annotator_sentiment,target,group
    df = df.drop(
        ["HITId", "directness", "annotator_sentiment", "target", "group"], axis=1
    )
    df = df.set_axis(["Message", "Label"], axis=1)
    df["Label"] = (df["Label"] != "normal").astype(int)
    # df = df["Message"].replace("@url", "",regex=True).replace("@user", "",regex=True)
    # Remark: We leave the @user and @url as they could provide valuable information
    return df
