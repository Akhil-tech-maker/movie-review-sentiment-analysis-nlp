import pandas as pd
import numpy as np
from src.preprocessing import TextPreprocessor

def predict_single(pipeline, text, model_name="logistic_regression"):
    """
    Predicts the sentiment of a single review using a trained pipeline.
    Returns a dict with:
    - prediction label
    - confidence percentage
    - class probabilities
    """
    # Prediction
    pred_class = pipeline.predict([text])[0]
    
    # Probabilities
    probs = {}
    confidence = 0.0
    if hasattr(pipeline, "predict_proba"):
        try:
            prob_array = pipeline.predict_proba([text])[0]
            classes = pipeline.classes_
            probs = {str(c): float(p) for c, p in zip(classes, prob_array)}
            
            # Confidence is the probability of the predicted class
            pred_idx = list(classes).index(pred_class)
            confidence = float(prob_array[pred_idx])
        except Exception as e:
            print(f"Could not compute probabilities: {e}")
            
    return {
        'review': text,
        'prediction': str(pred_class),
        'confidence': confidence,
        'probabilities': probs
    }

def predict_batch(pipeline, df, text_col):
    """
    Predicts sentiments for a batch of reviews in a DataFrame.
    Returns a DataFrame with columns: Review | Prediction | Confidence Score
    """
    texts = df[text_col].tolist()
    
    # Execute batch prediction
    predictions = pipeline.predict(texts)
    
    confidences = []
    if hasattr(pipeline, "predict_proba"):
        try:
            probs = pipeline.predict_proba(texts)
            classes = list(pipeline.classes_)
            for i, pred in enumerate(predictions):
                pred_idx = classes.index(pred)
                confidences.append(float(probs[i, pred_idx]))
        except Exception as e:
            print(f"Batch probability error: {e}")
            confidences = [1.0] * len(predictions)
    else:
        confidences = [1.0] * len(predictions)
        
    result_df = pd.DataFrame({
        'Review': texts,
        'Prediction': predictions,
        'Confidence Score': confidences
    })
    
    return result_df

def explain_prediction(pipeline, text, model_name, pos_label='positive'):
    """
    Explains the prediction of a single review using the model parameters.
    Works for Logistic Regression and Multinomial Naive Bayes.
    """
    # 1. Access components from the pipeline
    cleaner = pipeline.named_steps['cleaner']
    vectorizer = pipeline.named_steps['vectorizer']
    classifier = pipeline.named_steps['classifier']
    
    # 2. Extract words and transform
    preprocessed_res = cleaner.transform([text])
    clean_text = preprocessed_res[0] if len(preprocessed_res) > 0 else ""
    tokens = clean_text.split()
    
    if not tokens:
        return {
            'explanation_text': "The review contained no valid words after preprocessing to explain.",
            'positive_contributors': [],
            'negative_contributors': [],
            'model_type': model_name
        }
        
    # Vectorize
    vector = vectorizer.transform([clean_text])
    feature_names = vectorizer.get_feature_names_out()
    
    # Get active features in this text
    non_zero_indices = vector.nonzero()[1]
    active_features = [feature_names[idx] for idx in non_zero_indices]
    active_tfidf = [vector[0, idx] for idx in non_zero_indices]
    
    contributions = []
    
    classes = list(classifier.classes_)
    pos_idx = classes.index(pos_label) if pos_label in classes else 1
    neg_idx = 0 if pos_idx == 1 else 1
    
    # 3. Compute contributions based on model type
    if "logistic" in model_name.lower():
        # Logistic Regression: contribution = coef * TF-IDF value
        coefs = classifier.coef_[0] if classifier.coef_.ndim > 1 else classifier.coef_
        # For multi-class, grab correct class coefficient row
        if classifier.coef_.shape[0] > 1:
            coefs = classifier.coef_[pos_idx]
            
        for term, score in zip(active_features, active_tfidf):
            term_idx = list(feature_names).index(term)
            weight = coefs[term_idx]
            contribution = weight * score
            contributions.append({
                'word': term,
                'tfidf': score,
                'weight': weight,
                'contribution': contribution
            })
            
    elif "naive" in model_name.lower() or "bayes" in model_name.lower():
        # Naive Bayes: contribution = TF-IDF * (log_prob_pos - log_prob_neg)
        # log_prob_pos - log_prob_neg is the log-odds ratio
        feature_log_prob = classifier.feature_log_prob_
        log_odds = feature_log_prob[pos_idx] - feature_log_prob[neg_idx]
        
        for term, score in zip(active_features, active_tfidf):
            term_idx = list(feature_names).index(term)
            weight = log_odds[term_idx]
            contribution = weight * score
            contributions.append({
                'word': term,
                'tfidf': score,
                'weight': weight,
                'contribution': contribution
            })
    else:
        # Fallback if other model type
        return {
            'explanation_text': f"Explanations are not supported for model: {model_name}.",
            'positive_contributors': [],
            'negative_contributors': [],
            'model_type': model_name
        }
        
    # Sort contributions
    contributions = sorted(contributions, key=lambda x: x['contribution'], reverse=True)
    
    # Positive contributors (pushing towards Positive)
    pos_contrib = [c for c in contributions if c['contribution'] > 0]
    # Negative contributors (pushing towards Negative)
    neg_contrib = [c for c in contributions if c['contribution'] < 0]
    # Reverse sort negative contributors so the most negative (influencing Negative) is first
    neg_contrib = sorted(neg_contrib, key=lambda x: x['contribution'])
    
    # Format a human readable explanation
    prediction = pipeline.predict([text])[0]
    
    top_pos_words = [c['word'] for c in pos_contrib[:3]]
    top_neg_words = [c['word'] for c in neg_contrib[:3]]
    
    reason = ""
    if prediction == pos_label:
        if top_pos_words:
            reason = f"Words like {', '.join([f'\"{w}\"' for w in top_pos_words])} strongly contributed to the positive classification."
        else:
            reason = "The review contains mostly neutral or positive expressions that lean slightly positive."
    else:
        # Predict negative class
        neg_class = classes[neg_idx]
        if top_neg_words:
            reason = f"Words like {', '.join([f'\"{w}\"' for w in top_neg_words])} strongly contributed to the {neg_class} classification."
        else:
            reason = f"The review contains expressions that lean towards the {neg_class} classification."
            
    explanation_text = f"**Prediction:** {prediction.upper()}\n\n**Reason:** {reason}"
    
    return {
        'explanation_text': explanation_text,
        'positive_contributors': pos_contrib,
        'negative_contributors': neg_contrib,
        'model_type': model_name
    }

def get_global_feature_importance(pipeline, model_name, top_n=20):
    """
    Retrieves global feature importance (top words in the whole vocabulary) 
    from the Logistic Regression coefficients or Naive Bayes log odds.
    """
    vectorizer = pipeline.named_steps['vectorizer']
    classifier = pipeline.named_steps['classifier']
    feature_names = vectorizer.get_feature_names_out()
    
    if "logistic" in model_name.lower():
        coefs = classifier.coef_[0] if classifier.coef_.ndim > 1 else classifier.coef_
        df = pd.DataFrame({
            'feature': feature_names,
            'importance': coefs
        })
        # Positive coefs -> Positive sentiment
        # Negative coefs -> Negative sentiment
        top_positive = df.sort_values(by='importance', ascending=False).head(top_n)
        top_negative = df.sort_values(by='importance', ascending=True).head(top_n)
        return top_positive, top_negative
        
    elif "naive" in model_name.lower() or "bayes" in model_name.lower():
        feature_log_prob = classifier.feature_log_prob_
        # Standard binary assumption: 0 is negative, 1 is positive
        # If multi-class, grab correct log probs
        log_odds = feature_log_prob[1] - feature_log_prob[0]
        df = pd.DataFrame({
            'feature': feature_names,
            'importance': log_odds
        })
        top_positive = df.sort_values(by='importance', ascending=False).head(top_n)
        top_negative = df.sort_values(by='importance', ascending=True).head(top_n)
        return top_positive, top_negative
    else:
        return None, None
