from textblob import TextBlob
import matplotlib as plt
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from nltk.tokenize import sent_tokenize, word_tokenize 
from nltk.corpus import stopwords
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.tokenize.treebank import TreebankWordDetokenizer
from nltk.probability import FreqDist
import os

def text_summarize(text):
    sentences = sent_tokenize(text)
    words = word_tokenize(text.lower())
    stop_words = set(stopwords.words('english'))
    words = [word for word in words if word.isalnum() and word not in stop_words]

    # early exits for empty inputs
    if not sentences:
        return ""

    frequency_dist = FreqDist(words)
    if not frequency_dist:
        # if no meaningful words (e.g. all stopwords), fallback to first two sentences
        return ' '.join(sentences[:2])

    max_freq = max(frequency_dist.values())
    sentence_scores = {}

    for sentence in sentences:
        for word in word_tokenize(sentence.lower()):
            if word in frequency_dist.keys():
                if sentence in sentence_scores:
                    sentence_scores[sentence] += frequency_dist[word] / max_freq
                else:
                    sentence_scores[sentence] = frequency_dist[word] / max_freq

    summary_sentences = sorted(sentence_scores, key=sentence_scores.get, reverse=True)[:2]
    summary = TreebankWordDetokenizer().detokenize(summary_sentences)
    return summary

def sentiment_analysis(text):
    analysis = TextBlob(text)
    sentiment = SentimentIntensityAnalyzer()
    sent = sentiment.polarity_scores(text)
    # Use the VADER compound score to create human-friendly labels
    compound = sent.get('compound', 0.0)
    pos = sent.get('pos', 0.0)
    neu = sent.get('neu', 0.0)
    neg = sent.get('neg', 0.0)

    if compound >= 0.6:
        intensity = "Very Positive"
        emotion = "happy"
    elif compound >= 0.2:
        intensity = "Positive"
        emotion = "pleasant"
    elif compound > -0.2:
        intensity = "Neutral"
        emotion = "neutral"
    elif compound > -0.6:
        intensity = "Negative"
        emotion = "sad"
    else:
        intensity = "Very Negative"
        emotion = "angry"

    # Also incorporate TextBlob polarity for a second opinion (polarity in [-1,1])
    tb_pol = analysis.sentiment.polarity
    if abs(tb_pol) >= 0.6:
        tb_intensity = "strong"
    elif abs(tb_pol) >= 0.2:
        tb_intensity = "mild"
    else:
        tb_intensity = "neutral"

    # Return a human-readable description and a brief numeric breakdown (rounded)
    return f"{intensity} ({emotion}) — VADER: pos={pos:.2f}, neu={neu:.2f}, neg={neg:.2f}, compound={compound:.3f}; TextBlob: polarity={tb_pol:.3f} ({tb_intensity})"
         

def word_cloud(text, filename):
    wordcloud = WordCloud(width=800, height=400, background_color="white").generate(text)
    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud, interpolation="bilinear")
    plt.axis("off")
    plt.title("Word Cloud")
    file = f'static/images/{filename}'
    plt.savefig(file) 
    plt.close() 
    return file

