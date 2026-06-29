import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from textblob import TextBlob

def download_nltk_data():
    try:
        nltk.data.find('corpora/stopwords')
        nltk.data.find('corpora/wordnet')
        nltk.data.find('tokenizers/punkt')
        nltk.data.find('tokenizers/punkt_tab')
    except LookupError:
        nltk.download('stopwords')
        nltk.download('wordnet')
        nltk.download('punkt')
        nltk.download('punkt_tab')
        nltk.download('omw-1.4')

download_nltk_data()

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    """
    Cleans text by removing URLs, hashtags, punctuation, and stopwords,
    followed by tokenization and lemmatization.
    """
    if not isinstance(text, str):
        return ""
    
    # Lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove hashtags and mentions
    text = re.sub(r'\@\w+|\#', '', text)
    
    # Remove special characters and punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Tokenization and removing stopwords
    words = nltk.word_tokenize(text)
    filtered_words = [word for word in words if word not in stop_words]
    
    # Lemmatization
    lemmatized_words = [lemmatizer.lemmatize(word) for word in filtered_words]
    
    return ' '.join(lemmatized_words)

def extract_features(text):
    """
    Extracts emotion, subjectivity, and keywords using TextBlob and custom logic.
    """
    blob = TextBlob(text)
    subjectivity = blob.sentiment.subjectivity
    
    # Simple emotion detection based on keyword mapping
    happy_words = {'good', 'great', 'amazing', 'happy', 'love', 'perfect', 'awesome', 'excellent', 'best'}
    sad_words = {'sad', 'disappointed', 'bad', 'terrible', 'worst', 'hate', 'awful'}
    angry_words = {'angry', 'furious', 'mad', 'annoyed', 'frustrated'}
    excited_words = {'excited', 'thrilled', 'wow', 'incredible', 'eager'}
    
    words = set(nltk.word_tokenize(text.lower()))
    
    emotion = "Neutral"
    if words.intersection(happy_words):
        emotion = "Happy"
    elif words.intersection(sad_words):
        emotion = "Sad"
    elif words.intersection(angry_words):
        emotion = "Angry"
    elif words.intersection(excited_words):
        emotion = "Excited"

    keywords = [word for word, pos in blob.tags if pos.startswith('NN') or pos.startswith('JJ')]
    
    return {
        "emotion": emotion,
        "subjectivity": subjectivity,
        "keywords": list(set(keywords))[:5] # Top 5 keywords
    }
