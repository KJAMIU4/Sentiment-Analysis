#!/usr/bin/env python
# coding: utf-8

# In[1]:


import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.preprocessing.sequence import pad_sequences


# In[2]:


# Load the IMDB dataset, keeping only the top 10,000 most frequent words
vocab_size = 10000
max_len = 500  # We will cut/pad reviews to 500 words

(x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=vocab_size)


# In[3]:


# Pad sequences to ensure uniform length for input to the model
x_train = pad_sequences(x_train, maxlen=max_len)
x_test = pad_sequences(x_test, maxlen=max_len)


# In[4]:


# Pad sequences to ensure uniform length for input to the model
x_train = pad_sequences(x_train, maxlen=max_len)
x_test = pad_sequences(x_test, maxlen=max_len)


# In[5]:


# Build the model
model = Sequential()
model.add(Embedding(input_dim=vocab_size, output_dim=128, input_length=max_len))
model.add(LSTM(64, dropout=0.2, recurrent_dropout=0.2)) # 64 LSTM units
model.add(Dense(1, activation='sigmoid')) # Output layer for binary classification


# In[15]:


model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])


# In[17]:


# Train the model
history = model.fit(x_train, y_train,
                    batch_size=32,
                    epochs=5,
                    validation_data=(x_test, y_test))


# In[19]:


# Evaluate on test set
loss, accuracy = model.evaluate(x_test, y_test)
print(f'Test Accuracy: {accuracy:.2f}')


# In[20]:


# Save the entire model to a file
model.save('my_sentiment_model.keras')  # Recommended for Keras 3+
# or
# model.save('my_sentiment_model.h5')  # Older format, but still works


# In[21]:


from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np

# Load the saved model
loaded_model = load_model('my_sentiment_model.keras')
loaded_model


# In[25]:


# 1. Define your parameters (they MUST match what you used during training)
vocab_size = 10000
max_len = 500

# 2. Load the IMDB word index (mapping of word -> integer)
# The imdb.load_data function gives you this mapping
word_index = imdb.get_word_index()
word_index


# In[27]:


def predict_sentiment(review_text):
    """
    Predicts the sentiment (positive/negative) of a given review text.
    Returns a probability between 0 (negative) and 1 (positive).
    """
    # 1. Convert text to lowercase and split into words
    words = review_text.lower().split()
    # 2. Convert each word to its corresponding integer using the word_index.
    #    Use `word_index.get(word, 0) + 3` to match the encoding used by `imdb.load_data`.
    #    Words not in the top vocab_size are replaced with '2' (out-of-vocabulary token).
    encoded_review = []
    for word in words:
        # Get the integer ID for the word. If not found, default to 0, then add 3.
        index = word_index.get(word, 0)
        if index < vocab_size: # Only keep words in our vocabulary limit
            encoded_review.append(index + 3) # Offset of 3 is used by IMDB dataset
       # 3. Pad the sequence to the required length of max_len
    padded_review = pad_sequences([encoded_review], maxlen=max_len)
        # 4. Use the model to make a prediction
    prediction = loaded_model.predict(padded_review, verbose=0)
    # 5. The prediction is a probability (e.g., 0.92). Let's make it readable.
    probability = prediction[0][0]
    sentiment = "POSITIVE" if probability > 0.5 else "NEGATIVE"
    
    print(sentiment)


# In[29]:


predict_sentiment("the movie is terrific")


# In[ ]:




