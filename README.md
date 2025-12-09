# SMS_Spam_Detection_AIML_Python
Author: Simarpreet Singh
Student ID: 21153978
Course: School of Engineering, Auckland University of Technology (AUT)

Project Overview

The objective of this project is to build a machine learning pipeline for detecting spam messages in SMS text data. SMS spam is a common problem, and accurate classification of messages as either legitimate (ham) or unsolicited (spam) is crucial for improving user experience and preventing fraud.

This project explores both classical and modern natural language processing (NLP) approaches:

TF–IDF with Logistic Regression: a traditional machine learning method that converts text into numerical feature vectors and applies a linear classifier.

DistilBERT: a transformer-based deep learning model that leverages contextual embeddings for improved understanding of short messages.

The project also includes interpretability analysis using LIME (Local Interpretable Model-agnostic Explanations) to explain the predictions made by the models.

Repository Contents

SMS_Spam_detection.ipynb – The Jupyter notebook containing:

Loading and exploring the dataset

Data preprocessing, including text cleaning and vectorization

Training and evaluating a TF–IDF + Logistic Regression classifier

Fine-tuning and evaluating a DistilBERT model for spam detection

Applying LIME to interpret model predictions

Comparison of model performance and analysis of results

README.md – Project overview, methodology, instructions, and references

Dataset

The dataset used in this project is the SMS Spam Collection Dataset from the UCI Machine Learning Repository.

Description: A set of 5,574 English SMS messages labeled as ham (legitimate) or spam (unwanted).

Format: CSV file with two columns:

label – ham or spam

message – the text of the SMS

The dataset provides a balanced representation of both spam and legitimate messages, making it suitable for binary classification tasks.

Methodology

The workflow of this project is divided into the following stages:

1. Data Preprocessing

Removing unnecessary characters and punctuation

Converting text to lowercase

Tokenization and optional stopword removal

Splitting the dataset into training and testing sets

2. TF–IDF + Logistic Regression

Converting text messages into TF–IDF vectors

Training a Logistic Regression classifier on these features

Evaluating the classifier using metrics such as accuracy, precision, recall, and F1-score

Benefits: fast training, easy to interpret, good baseline performance

3. DistilBERT Model

Loading a pre-trained DistilBERT model from Hugging Face Transformers

Fine-tuning it for the binary classification task

Using tokenization and attention masks suitable for transformer models

Evaluating model performance on the test set

Benefits: better understanding of context, improved accuracy, ability to handle nuances in language

4. Interpretability with LIME

Applying LIME to highlight which words contributed most to the model's predictions

Understanding model behavior and verifying that predictions are based on meaningful features

Evaluation Metrics

Models are evaluated using the following metrics:

Accuracy: Overall correctness of the predictions

Precision: How many predicted spam messages were actually spam

Recall: How many actual spam messages were correctly identified

F1-Score: Harmonic mean of precision and recall, providing a balance between the two

The comparison of models shows trade-offs between interpretability and predictive power.

Usage Instructions

Clone the repository:

git clone https://github.com/your-username/sms-spam-detection.git
cd sms-spam-detection


Install required Python libraries (tested with Python 3.12):

pip install pandas numpy scikit-learn torch transformers lime


Launch the Jupyter notebook:

jupyter notebook SMS_Spam_detection.ipynb


Follow the notebook to:

Explore the dataset

Train and evaluate models

Generate interpretation reports using LIME

Results

TF–IDF + Logistic Regression: Provides a strong baseline with fast training and reasonably high accuracy. Particularly effective for simple keyword-based spam detection.

DistilBERT: Achieves higher accuracy and better handles messages where context matters. Slower to train but more powerful for nuanced text classification.

Interpretability: LIME explanations confirm that models focus on meaningful words such as "win," "free," or "call" in spam detection.

Potential Improvements

Experiment with more advanced transformer models such as BERT-base or RoBERTa

Incorporate data augmentation to handle class imbalance

Implement a production-ready pipeline for real-time SMS spam detection

Explore ensemble methods combining classical and transformer-based models

References

SMS Spam Collection Dataset – UCI Machine Learning Repository

Hugging Face Transformers Documentation: https://huggingface.co/transformers/

LIME: https://github.com/marcotcr/lime

Scikit-learn Documentation: https://scikit-learn.org/
