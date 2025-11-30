Movie Review Sentiment Analysis using LSTM

This project builds an LSTM-based sentiment analysis model to classify movie reviews as positive or negative.
The dataset is loaded using the Kaggle API, preprocessed, tokenized, padded, and finally trained using a deep learning model built with TensorFlow/Keras.

🚀 Project Workflow

Import Dependencies

TensorFlow/Keras

Scikit-learn

Pandas

Kaggle API

Tokenizer, pad_sequences

Dataset Collection (Kaggle API)

Kaggle token (kaggle.json) is loaded

Dataset is downloaded and extracted

Data Preprocessing

Text cleaning

Train–test split

Tokenization

Sequence padding

Model Architecture (LSTM)

Embedding layer

LSTM layer

Dense output with sigmoid activation

Training

Binary cross-entropy loss

Adam optimizer

Trained on processed review sequences

Evaluation

Accuracy

Loss

Predictions on new reviews

Predictive System

Enter any movie review text

Model returns positive or negative sentiment

📦 Requirements

Install required libraries:

pip install pandas scikit-learn tensorflow kaggle

🔑 Kaggle API Setup

Create and place your kaggle.json in:

Windows: C:\Users\<username>\.kaggle\
Linux/Mac: ~/.kaggle/