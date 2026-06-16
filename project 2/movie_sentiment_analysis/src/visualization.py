import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from sklearn.feature_extraction.text import CountVectorizer

# Cohesive Premium Design Color Palette
COLOR_PRIMARY = '#1E3A8A'     # Deep Navy
COLOR_SECONDARY = '#0D9488'   # Teal
COLOR_ACCENT = '#F59E0B'      # Amber/Gold
COLOR_POSITIVE = '#10B981'    # Emerald Green
COLOR_NEGATIVE = '#EF4444'    # Rose Red
COLOR_MUTED = '#6B7280'       # Gray

def get_top_ngrams(corpus, ngram_range=(1, 1), top_n=20):
    """
    Finds the most frequent n-grams in the corpus.
    """
    if not corpus or len(corpus) == 0:
        return pd.DataFrame(columns=['ngram', 'count'])
        
    try:
        vec = CountVectorizer(ngram_range=ngram_range, stop_words='english').fit(corpus)
        bag_of_words = vec.transform(corpus)
        sum_words = bag_of_words.sum(axis=0)
        words_freq = [(word, sum_words[0, idx]) for word, idx in vec.vocabulary_.items()]
        words_freq = sorted(words_freq, key=lambda x: x[1], reverse=True)
        return pd.DataFrame(words_freq[:top_n], columns=['ngram', 'count'])
    except Exception as e:
        print(f"Error extracting ngrams: {e}")
        # Return empty df with correct columns
        return pd.DataFrame(columns=['ngram', 'count'])

def plot_sentiment_distribution(df, target_col):
    """
    Plots a bar chart of the sentiment distribution.
    """
    counts = df[target_col].value_counts().reset_index()
    counts.columns = ['Sentiment', 'Count']
    
    # Custom color mapping based on class name
    color_map = {}
    for val in counts['Sentiment'].unique():
        val_str = str(val).lower()
        if 'pos' in val_str or '1' in val_str:
            color_map[val] = COLOR_POSITIVE
        elif 'neg' in val_str or '0' in val_str:
            color_map[val] = COLOR_NEGATIVE
        else:
            color_map[val] = COLOR_PRIMARY
            
    fig = px.bar(
        counts, x='Sentiment', y='Count', color='Sentiment',
        color_discrete_map=color_map,
        title='Sentiment Class Distribution',
        template='plotly_white'
    )
    fig.update_layout(showlegend=False, title_x=0.5, font=dict(family="Inter, sans-serif"))
    return fig

def plot_sentiment_pie(df, target_col):
    """
    Plots a pie chart of positive vs negative reviews.
    """
    counts = df[target_col].value_counts().reset_index()
    counts.columns = ['Sentiment', 'Count']
    
    color_map = {}
    for val in counts['Sentiment'].unique():
        val_str = str(val).lower()
        if 'pos' in val_str or '1' in val_str:
            color_map[val] = COLOR_POSITIVE
        elif 'neg' in val_str or '0' in val_str:
            color_map[val] = COLOR_NEGATIVE
        else:
            color_map[val] = COLOR_PRIMARY
            
    fig = px.pie(
        counts, values='Count', names='Sentiment',
        color='Sentiment', color_discrete_map=color_map,
        title='Proportion of Sentiments',
        hole=0.4
    )
    fig.update_layout(title_x=0.5, font=dict(family="Inter, sans-serif"))
    fig.update_traces(textinfo='percent+label', textposition='inside')
    return fig

def plot_text_length_distribution(df, text_col, target_col=None):
    """
    Plots a histogram of the text length distribution.
    """
    df_copy = df.copy()
    df_copy['length'] = df_copy[text_col].astype(str).str.len()
    
    if target_col and target_col in df.columns:
        fig = px.histogram(
            df_copy, x='length', color=target_col,
            marginal='box', barmode='overlay',
            color_discrete_sequence=[COLOR_POSITIVE, COLOR_NEGATIVE],
            title='Review Characters Length Distribution',
            template='plotly_white'
        )
    else:
        fig = px.histogram(
            df_copy, x='length',
            marginal='box',
            color_discrete_sequence=[COLOR_PRIMARY],
            title='Review Characters Length Distribution',
            template='plotly_white'
        )
    fig.update_layout(title_x=0.5, font=dict(family="Inter, sans-serif"), xaxis_title='Number of Characters')
    return fig

def plot_word_count_distribution(df, text_col, target_col=None):
    """
    Plots a histogram of the word count distribution.
    """
    df_copy = df.copy()
    df_copy['word_count'] = df_copy[text_col].astype(str).apply(lambda x: len(x.split()))
    
    if target_col and target_col in df.columns:
        fig = px.histogram(
            df_copy, x='word_count', color=target_col,
            marginal='box', barmode='overlay',
            color_discrete_sequence=[COLOR_POSITIVE, COLOR_NEGATIVE],
            title='Review Word Count Distribution',
            template='plotly_white'
        )
    else:
        fig = px.histogram(
            df_copy, x='word_count',
            marginal='box',
            color_discrete_sequence=[COLOR_PRIMARY],
            title='Review Word Count Distribution',
            template='plotly_white'
        )
    fig.update_layout(title_x=0.5, font=dict(family="Inter, sans-serif"), xaxis_title='Number of Words')
    return fig

def plot_ngram_frequency(df_ngrams, title):
    """
    Plots a horizontal bar chart of top N-grams.
    """
    fig = px.bar(
        df_ngrams, x='count', y='ngram', orientation='h',
        color='count', color_continuous_scale='tealgrn',
        title=title, template='plotly_white'
    )
    fig.update_layout(
        title_x=0.5, 
        font=dict(family="Inter, sans-serif"),
        yaxis={'categoryorder': 'total ascending'},
        xaxis_title='Frequency Count',
        yaxis_title='N-gram'
    )
    return fig

def generate_wordcloud_figure(text, title, colormap='viridis'):
    """
    Generates a wordcloud image and returns the Matplotlib figure.
    """
    if not text.strip():
        # Fallback empty text to avoid WordCloud crash
        text = "empty reviews"
        
    wc = WordCloud(
        width=800, height=450, 
        background_color='#0E1117',  # Matches Streamlit dark background nicely
        colormap=colormap, 
        max_words=100,
        contour_color='#1E3A8A',
        contour_width=2
    ).generate(text)
    
    fig, ax = plt.subplots(figsize=(8, 4.5), facecolor='#0E1117')
    ax.imshow(wc, interpolation='bilinear')
    ax.axis('off')
    # Tight layout to avoid margins
    plt.tight_layout(pad=0)
    return fig

def plot_confusion_matrix_heatmap(cm, classes):
    """
    Plots a Confusion Matrix as a heatmap using Plotly.
    """
    z = cm
    x = classes
    y = classes
    
    # Text annotations
    hover_text = [[f"True Class: {true}, Predicted Class: {pred}<br>Count: {count}" 
                   for pred, count in zip(classes, row)] 
                  for true, row in zip(classes, cm)]
                  
    annotations = []
    for step_y, row in enumerate(cm):
        for step_x, val in enumerate(row):
            annotations.append(
                go.layout.Annotation(
                    text=str(val),
                    x=classes[step_x],
                    y=classes[step_y],
                    xref='x1',
                    yref='y1',
                    font=dict(color='white' if val > np.max(cm)/2 else 'black', size=16),
                    showarrow=False
                )
            )
            
    fig = go.Figure(data=go.Heatmap(
        z=z, x=x, y=y,
        colorscale='Teal',
        hoverinfo='text',
        text=hover_text
    ))
    
    fig.update_layout(
        title='Confusion Matrix',
        title_x=0.5,
        xaxis_title='Predicted Class',
        yaxis_title='True Class',
        annotations=annotations,
        font=dict(family="Inter, sans-serif"),
        template='plotly_white'
    )
    return fig

def plot_roc_curve(roc_data, auc_score=None):
    """
    Plots the ROC curve using Plotly.
    """
    fpr = roc_data.get('fpr', [])
    tpr = roc_data.get('tpr', [])
    
    fig = go.Figure()
    
    # Diagonal baseline
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode='lines',
        line=dict(dash='dash', color='gray'),
        name='Random Classifier'
    ))
    
    # ROC curve
    name = 'ROC Curve'
    if auc_score is not None:
        name += f' (AUC = {auc_score:.4f})'
        
    fig.add_trace(go.Scatter(
        x=fpr, y=tpr,
        mode='lines',
        line=dict(color=COLOR_SECONDARY, width=3),
        name=name
    ))
    
    fig.update_layout(
        title='Receiver Operating Characteristic (ROC) Curve',
        title_x=0.5,
        xaxis_title='False Positive Rate (FPR)',
        yaxis_title='True Positive Rate (TPR)',
        xaxis=dict(range=[-0.01, 1.01]),
        yaxis=dict(range=[-0.01, 1.01]),
        font=dict(family="Inter, sans-serif"),
        template='plotly_white',
        legend=dict(x=0.6, y=0.1, bordercolor="lightgray", borderwidth=1)
    )
    return fig

def plot_pr_curve(pr_data):
    """
    Plots the Precision-Recall curve using Plotly.
    """
    precision = pr_data.get('precision', [])
    recall = pr_data.get('recall', [])
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=recall, y=precision,
        mode='lines',
        line=dict(color=COLOR_PRIMARY, width=3),
        name='Precision-Recall Curve'
    ))
    
    fig.update_layout(
        title='Precision-Recall (PR) Curve',
        title_x=0.5,
        xaxis_title='Recall (Sensitivity)',
        yaxis_title='Precision (PPV)',
        xaxis=dict(range=[-0.01, 1.01]),
        yaxis=dict(range=[-0.01, 1.01]),
        font=dict(family="Inter, sans-serif"),
        template='plotly_white'
    )
    return fig

def plot_metric_comparison(comparison_df):
    """
    Plots a grouped bar chart comparing accuracy, precision, recall, and f1 score.
    """
    # Reshape df for plotting
    df_melted = comparison_df.melt(
        id_vars=['Model'], 
        value_vars=['Accuracy', 'Precision', 'Recall', 'F1-Score'],
        var_name='Metric', 
        value_name='Score'
    )
    
    fig = px.bar(
        df_melted, x='Metric', y='Score', color='Model',
        barmode='group',
        color_discrete_sequence=[COLOR_PRIMARY, COLOR_SECONDARY, COLOR_ACCENT],
        title='Model Metric Comparison',
        template='plotly_white'
    )
    fig.update_layout(
        title_x=0.5,
        font=dict(family="Inter, sans-serif"),
        yaxis=dict(range=[0, 1.05]),
        yaxis_title='Score Value'
    )
    return fig

def plot_feature_importance_plotly(df_importance, title):
    """
    Plots feature importance coefficients/log-odds using Plotly.
    """
    # Color positive coefficients green and negative coefficients red
    df_importance = df_importance.copy()
    df_importance['color'] = np.where(df_importance['importance'] >= 0, COLOR_POSITIVE, COLOR_NEGATIVE)
    
    fig = px.bar(
        df_importance, x='importance', y='feature',
        color='color',
        color_discrete_map={COLOR_POSITIVE: COLOR_POSITIVE, COLOR_NEGATIVE: COLOR_NEGATIVE},
        orientation='h',
        title=title,
        template='plotly_white'
    )
    
    fig.update_layout(
        title_x=0.5,
        font=dict(family="Inter, sans-serif"),
        showlegend=False,
        xaxis_title='Coefficient / Influence Weight',
        yaxis_title='Term',
        yaxis={'categoryorder': 'total ascending'}
    )
    return fig
