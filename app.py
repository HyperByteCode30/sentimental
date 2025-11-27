# app.py - Flask Backend for ML Sentiment Analysis
# Install: pip install flask flask-cors pandas numpy scikit-learn nltk joblib

from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score, 
                             recall_score, f1_score, classification_report)
import joblib
import io
import json

# Download NLTK data
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

app = Flask(__name__)
CORS(app)

# Global variables for models
models = {}
vectorizer = None
best_model = None
best_model_name = None
training_results = None

class MLSentimentAnalyzer:
    def __init__(self):
        self.vectorizer = None
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        
    def preprocess_text(self, text):
        """Preprocess text with NLP techniques"""
        review = re.sub('[^a-zA-Z]', ' ', str(text))
        review = review.lower()
        review = review.split()
        
        ps = PorterStemmer()
        all_stopwords = stopwords.words('english')
        all_stopwords.remove('not')
        if 'no' in all_stopwords:
            all_stopwords.remove('no')
        
        review = [ps.stem(word) for word in review if word not in set(all_stopwords)]
        review = ' '.join(review)
        
        return review
    
    def prepare_corpus(self, texts):
        """Prepare corpus from texts"""
        corpus = []
        for text in texts:
            processed = self.preprocess_text(text)
            corpus.append(processed)
        return corpus
    
    def train(self, df, text_column, label_column):
        """Train multiple ML models"""
        # Prepare corpus
        corpus = self.prepare_corpus(df[text_column])
        
        # Vectorization
        self.vectorizer = TfidfVectorizer(max_features=1500, ngram_range=(1, 2))
        X = self.vectorizer.fit_transform(corpus).toarray()
        
        # Get labels
        y = df[label_column].values
        
        # Convert text labels to binary if needed
        if y.dtype == 'object':
            unique_labels = np.unique(y)
            if len(unique_labels) == 2:
                label_map = {unique_labels[0]: 0, unique_labels[1]: 1}
                y = np.array([label_map.get(label, 0) for label in y])
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train models
        models_to_train = {
            'Naive Bayes': MultinomialNB(),
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'SVM': SVC(kernel='linear', probability=True, random_state=42)
        }
        
        results = {}
        
        for name, model in models_to_train.items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            results[name] = {
                'model': model,
                'accuracy': float(accuracy_score(y_test, y_pred)),
                'precision': float(precision_score(y_test, y_pred)),
                'recall': float(recall_score(y_test, y_pred)),
                'f1_score': float(f1_score(y_test, y_pred)),
                'confusion_matrix': confusion_matrix(y_test, y_pred).tolist()
            }
        
        self.models = results
        
        # Select best model
        best_name = max(results.keys(), key=lambda x: results[x]['f1_score'])
        self.best_model = results[best_name]['model']
        self.best_model_name = best_name
        
        return results
    
    def predict(self, text):
        """Predict sentiment for text"""
        processed = self.preprocess_text(text)
        vectorized = self.vectorizer.transform([processed]).toarray()
        prediction = self.best_model.predict(vectorized)[0]
        
        if hasattr(self.best_model, 'predict_proba'):
            proba = self.best_model.predict_proba(vectorized)[0]
            confidence = float(max(proba))
        else:
            confidence = None
        
        sentiment = "Positive" if prediction == 1 else "Negative"
        return sentiment, confidence
    
    def batch_predict(self, texts):
        """Predict sentiment for multiple texts"""
        results = []
        for text in texts:
            sentiment, confidence = self.predict(text)
            results.append({
                'text': text,
                'sentiment': sentiment,
                'confidence': confidence
            })
        return results

# Initialize analyzer
analyzer = MLSentimentAnalyzer()

@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'message': 'ML Sentiment Analysis API is running'})

@app.route('/api/train', methods=['POST'])
def train_model():
    """Train ML models on uploaded dataset"""
    try:
        # Get file and parameters
        file = request.files.get('file')
        text_column = request.form.get('textColumn')
        label_column = request.form.get('labelColumn')
        
        if not file:
            return jsonify({'error': 'No file provided'}), 400
        
        # Read file
        if file.filename.endswith('.csv'):
            df = pd.read_csv(file)
        elif file.filename.endswith('.tsv'):
            df = pd.read_csv(file, delimiter='\t')
        elif file.filename.endswith('.json'):
            df = pd.read_json(file)
        else:
            return jsonify({'error': 'Unsupported file format'}), 400
        
        # Validate columns
        if text_column not in df.columns:
            return jsonify({'error': f'Column {text_column} not found'}), 400
        
        if label_column and label_column not in df.columns:
            return jsonify({'error': f'Column {label_column} not found'}), 400
        
        # Train models
        results = analyzer.train(df, text_column, label_column)
        
        # Prepare response
        response = {
            'success': True,
            'message': 'Models trained successfully',
            'best_model': analyzer.best_model_name,
            'results': {
                name: {
                    'accuracy': metrics['accuracy'],
                    'precision': metrics['precision'],
                    'recall': metrics['recall'],
                    'f1_score': metrics['f1_score'],
                    'confusion_matrix': metrics['confusion_matrix']
                }
                for name, metrics in results.items()
            },
            'dataset_info': {
                'total_samples': len(df),
                'columns': list(df.columns)
            }
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict', methods=['POST'])
def predict_sentiment():
    """Predict sentiment for single text"""
    try:
        data = request.get_json()
        text = data.get('text')
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        if not analyzer.best_model:
            return jsonify({'error': 'No trained model available. Please train a model first.'}), 400
        
        sentiment, confidence = analyzer.predict(text)
        
        return jsonify({
            'text': text,
            'sentiment': sentiment,
            'confidence': confidence
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict-batch', methods=['POST'])
def predict_batch():
    """Predict sentiment for uploaded dataset"""
    try:
        file = request.files.get('file')
        text_column = request.form.get('textColumn')
        
        if not file:
            return jsonify({'error': 'No file provided'}), 400
        
        if not analyzer.best_model:
            return jsonify({'error': 'No trained model available. Please train a model first.'}), 400
        
        # Read file
        if file.filename.endswith('.csv'):
            df = pd.read_csv(file)
        elif file.filename.endswith('.tsv'):
            df = pd.read_csv(file, delimiter='\t')
        elif file.filename.endswith('.json'):
            df = pd.read_json(file)
        else:
            return jsonify({'error': 'Unsupported file format'}), 400
        
        if text_column not in df.columns:
            return jsonify({'error': f'Column {text_column} not found'}), 400
        
        # Predict
        predictions = analyzer.batch_predict(df[text_column].tolist())
        
        # Calculate statistics
        sentiment_counts = {}
        for pred in predictions:
            sentiment = pred['sentiment']
            sentiment_counts[sentiment] = sentiment_counts.get(sentiment, 0) + 1
        
        avg_confidence = np.mean([p['confidence'] for p in predictions if p['confidence']])
        
        return jsonify({
            'success': True,
            'predictions': predictions,
            'statistics': {
                'total': len(predictions),
                'sentiment_counts': sentiment_counts,
                'average_confidence': float(avg_confidence)
            }
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/model-info', methods=['GET'])
def model_info():
    """Get information about trained models"""
    if not analyzer.best_model:
        return jsonify({'error': 'No trained model available'}), 400
    
    return jsonify({
        'best_model': analyzer.best_model_name,
        'available': True,
        'models': list(analyzer.models.keys()) if analyzer.models else []
    })

if __name__ == '__main__':
    print("="*80)
    print("🤖 ML SENTIMENT ANALYSIS API SERVER")
    print("="*80)
    print("✅ Server starting on http://localhost:5000")
    print("📊 Endpoints:")
    print("   - POST /api/train - Train models")
    print("   - POST /api/predict - Single prediction")
    print("   - POST /api/predict-batch - Batch prediction")
    print("   - GET  /api/model-info - Model information")
    print("="*80)
    
    app.run(debug=True, port=5000)