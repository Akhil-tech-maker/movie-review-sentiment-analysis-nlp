import os
import sys
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import joblib

# Ensure src directory is in Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import custom package modules
from src.utils import init_session_state, download_nltk_resources, initialize_directories
from src.data_handler import load_dataset, get_data_diagnostics, detect_columns, generate_sample_dataset
from src.preprocessing import TextPreprocessor
from src.feature_engineering import FeatureEngineer
from src.models import (
    perform_data_split, get_logistic_regression_model, get_naive_bayes_model,
    build_and_train_pipeline, save_model_artifact, load_model_artifact, list_model_versions
)
from src.evaluation import evaluate_model, compare_models
from src.prediction import predict_single, predict_batch, explain_prediction, get_global_feature_importance
from src.visualization import (
    get_top_ngrams, plot_sentiment_distribution, plot_sentiment_pie,
    plot_text_length_distribution, plot_word_count_distribution,
    plot_ngram_frequency, generate_wordcloud_figure, plot_confusion_matrix_heatmap,
    plot_roc_curve, plot_pr_curve, plot_metric_comparison, plot_feature_importance_plotly
)
from src.report_generator import generate_pdf_report, export_predictions_excel

# --- Page Configuration ---
st.set_page_config(
    page_title="Movie Review Sentiment Analysis Hub",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Initialize Resources and Session State ---
init_session_state()

# --- Custom Premium CSS ---
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Outfit', sans-serif;
        color: #1E3A8A;
    }
    
    /* Modern Glassmorphic KPI Cards */
    .kpi-container {
        display: flex;
        flex-wrap: wrap;
        gap: 1.5rem;
        margin-bottom: 2rem;
    }
    
    .kpi-card {
        flex: 1;
        min-width: 200px;
        background: rgba(255, 255, 255, 0.08);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.2);
        border-radius: 16px;
        padding: 1.5rem;
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.08);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    
    .kpi-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 40px 0 rgba(31, 38, 135, 0.15);
    }
    
    .kpi-title {
        font-size: 0.875rem;
        font-weight: 500;
        color: #6B7280;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.5rem;
    }
    
    .kpi-value {
        font-size: 2.25rem;
        font-weight: 700;
        color: #1E3A8A;
        line-height: 1;
        margin-bottom: 0.25rem;
    }
    
    .kpi-subtitle {
        font-size: 0.75rem;
        color: #10B981;
        font-weight: 500;
    }
    
    /* Color coding widgets */
    .pred-pos {
        background-color: #D1FAE5;
        color: #065F46;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #10B981;
        font-weight: 600;
    }
    
    .pred-neg {
        background-color: #FEE2E2;
        color: #991B1B;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #EF4444;
        font-weight: 600;
    }
    
    /* Elegant styling for buttons */
    div.stButton > button:first-child {
        background-color: #1E3A8A;
        color: white;
        border-radius: 8px;
        padding: 0.5rem 2rem;
        font-weight: 500;
        border: none;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        transition: all 0.3s ease;
    }
    
    div.stButton > button:first-child:hover {
        background-color: #0D9488;
        transform: translateY(-2px);
        box-shadow: 0 6px 12px -2px rgba(0, 0, 0, 0.15);
    }
    </style>
""", unsafe_allow_html=True)

# --- Navigation Sidebar ---
st.sidebar.image("https://img.icons8.com/color/96/000000/movie-projector.png", width=80)
st.sidebar.title("Sentiment Hub")
st.sidebar.markdown("*NLP & ML Dashboard*")

pages = [
    "Home",
    "Dataset Upload",
    "Exploratory Data Analysis",
    "Text Preprocessing",
    "Feature Engineering",
    "Model Training",
    "Model Evaluation",
    "Sentiment Prediction",
    "Batch Prediction",
    "Export Reports"
]

selected_page = st.sidebar.radio("Navigation Menu", pages)

# --- Default Dataset Generation ---
# Automatically create data folder and a default dataset if empty
data_dir = os.path.join(st.session_state.base_path, 'data')
default_csv_path = generate_sample_dataset(data_dir)

if st.session_state.raw_df is None:
    st.session_state.raw_df = load_dataset(default_csv_path)
    text_col, target_col = detect_columns(st.session_state.raw_df)
    st.session_state.text_col = text_col
    st.session_state.target_col = target_col

# Ensure we have active df
df = st.session_state.raw_df
text_col = st.session_state.text_col
target_col = st.session_state.target_col

# Pre-fill cleaned columns if preprocessed is active
cleaned_df = st.session_state.cleaned_df if st.session_state.preprocessed else None

# --- Calculate Global KPI Metrics ---
total_reviews = len(df)
pos_reviews = 0
neg_reviews = 0
class_dist_text = "N/A"
if target_col and target_col in df.columns:
    dist = df[target_col].value_counts().to_dict()
    # Find pos class count
    pos_cand = [k for k in dist.keys() if 'pos' in str(k).lower() or '1' in str(k).lower()]
    neg_cand = [k for k in dist.keys() if 'neg' in str(k).lower() or '0' in str(k).lower()]
    
    pos_key = pos_cand[0] if pos_cand else (list(dist.keys())[0] if dist else None)
    neg_key = neg_cand[0] if neg_cand else (list(dist.keys())[1] if len(dist) > 1 else None)
    
    pos_reviews = dist.get(pos_key, 0)
    neg_reviews = dist.get(neg_key, 0)
    class_dist_text = f"{pos_reviews} Pos / {neg_reviews} Neg"

vocab_size = "N/A"
if st.session_state.vectorizer is not None:
    try:
        vocab_size = len(st.session_state.vectorizer.get_feature_names_out())
    except:
        pass

best_accuracy = "N/A"
best_model_name = "None"
if st.session_state.model_metrics:
    accs = {model: m['accuracy'] for model, m in st.session_state.model_metrics.items() if m}
    if accs:
        best_model_name = max(accs, key=accs.get)
        best_accuracy = f"{accs[best_model_name] * 100:.2f}%"

# --- KPI Card Section HTML ---
def render_kpi_section():
    st.markdown(f"""
        <div class="kpi-container">
            <div class="kpi-card">
                <div class="kpi-title">Total Reviews</div>
                <div class="kpi-value">{total_reviews}</div>
                <div class="kpi-subtitle">Loaded Dataset</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">Sentiment Distribution</div>
                <div class="kpi-value" style="font-size: 1.5rem; padding-top: 0.5rem; padding-bottom: 0.3rem;">{class_dist_text}</div>
                <div class="kpi-subtitle">Class breakdown</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">Vocabulary Size</div>
                <div class="kpi-value">{vocab_size}</div>
                <div class="kpi-subtitle">Distinct Features</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">Best Model Accuracy</div>
                <div class="kpi-value">{best_accuracy}</div>
                <div class="kpi-subtitle">Model: {best_model_name.replace('_', ' ').title()}</div>
            </div>
        </div>
    """, unsafe_allow_html=True)


# ==========================================
# PAGE: HOME
# ==========================================
if selected_page == "Home":
    st.title("🎬 Movie Review Sentiment Analysis Hub")
    st.markdown("---")
    
    render_kpi_section()
    
    col1, col2 = st.columns([2, 1])
    with col1:
        st.subheader("Welcome to the Sentiment Analysis Platform")
        st.write(
            "This application provides an end-to-end Machine Learning and Natural Language Processing "
            "pipeline to classify movie reviews. It leverages modular Python scripting and Scikit-learn pipelines "
            "to offer configurable cleaning, vectorization, training, and real-time explanations."
        )
        st.write(
            "Currently, the platform has initialized a default IMDB Movie Review sample dataset (100 reviews) "
            "so you can navigate the entire workflow. You can upload your own custom datasets at any time "
            "via the **Dataset Upload** tab in the sidebar."
        )
        
        st.markdown("""
        ### Workflow Highlights
        1. **Ingest Custom Data**: Upload CSV datasets and auto-detect review text and target class columns.
        2. **EDA Dashboard**: Interactively explore review characteristics, word distributions, and N-gram ratios.
        3. **NLP Preprocessing**: Custom clean and tokenize text. Select Lemmatization or Stemming on the fly.
        4. **Vectorization Tuning**: Fine-tune TF-IDF and CountVectorizer features.
        5. **Interactive Model Training**: Configure Logistic Regression regularization or Naive Bayes smoothing.
        6. **Model Evaluation**: Compare metrics (Accuracy, ROC curves, PR curves) and export compiled PDF reports.
        7. **Explainable AI (XAI)**: Enter any review and dissect the specific words influencing the model's decisions.
        """)
        
    with col2:
        st.subheader("Pipeline Components")
        st.markdown("""
        - **Data Ingestion** (`data_handler.py`)
        - **NLP Cleaner** (`preprocessing.py`)
        - **Feature Vectorizers** (`feature_engineering.py`)
        - **ML Estimators** (`models.py`)
        - **Evaluator** (`evaluation.py`)
        - **XAI Engine** (`prediction.py`)
        - **Plotly Visuals** (`visualization.py`)
        - **PDF Exporter** (`report_generator.py`)
        """)
        st.info("💡 Tip: Try clicking **Model Training** -> **Train Models** right away to inspect evaluation charts and real-time predictions using the default dataset!")


# ==========================================
# PAGE: DATASET UPLOAD
# ==========================================
elif selected_page == "Dataset Upload":
    st.title("📂 Dataset Management & Diagnostics")
    st.markdown("---")
    
    # Dataset source selection
    data_source = st.radio("Select Dataset Source:", ["Use Default Sample Movie Dataset", "Upload Custom CSV File"])
    
    if data_source == "Upload Custom CSV File":
        uploaded_file = st.file_uploader("Upload CSV review dataset", type=["csv"])
        if uploaded_file is not None:
            try:
                uploaded_df = pd.read_csv(uploaded_file)
                st.success("File uploaded successfully!")
                st.session_state.raw_df = uploaded_df
                # Reset preprocessed flag when new file is uploaded
                st.session_state.preprocessed = False
                st.session_state.cleaned_df = None
                
                # Detect columns
                t_col, l_col = detect_columns(uploaded_df)
                st.session_state.text_col = t_col
                st.session_state.target_col = l_col
            except Exception as e:
                st.error(f"Error loading file: {e}")
    else:
        # Revert to default
        if st.session_state.raw_df is None or len(st.session_state.raw_df) != 100:
            st.session_state.raw_df = load_dataset(default_csv_path)
            t_col, l_col = detect_columns(st.session_state.raw_df)
            st.session_state.text_col = t_col
            st.session_state.target_col = l_col
            st.session_state.preprocessed = False
            st.session_state.cleaned_df = None
            st.success("Loaded default sample movie dataset.")
            
    df = st.session_state.raw_df
    
    # Manual override columns
    st.subheader("Column Configuration")
    col1, col2 = st.columns(2)
    with col1:
        text_col = st.selectbox(
            "Review Text Column (Input):", 
            df.columns, 
            index=list(df.columns).index(st.session_state.text_col) if st.session_state.text_col in df.columns else 0
        )
        st.session_state.text_col = text_col
    with col2:
        target_col = st.selectbox(
            "Sentiment Target Column (Label):", 
            df.columns, 
            index=list(df.columns).index(st.session_state.target_col) if st.session_state.target_col in df.columns else (1 if len(df.columns) > 1 else 0)
        )
        st.session_state.target_col = target_col
        
    st.markdown("---")
    
    # Run diagnostics
    diagnostics = get_data_diagnostics(df, text_col, target_col)
    
    # Render diagnostics display
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"**Dataset Dimensions:** `{diagnostics['shape'][0]}` rows, `{diagnostics['shape'][1]}` columns")
        st.markdown(f"**Duplicate Rows:** `{diagnostics['duplicate_rows']}`")
    with col2:
        st.markdown("**Column Data Types:**")
        st.json(diagnostics['dtypes'])
    with col3:
        st.markdown("**Missing Values:**")
        st.json(diagnostics['missing_values'])
        
    st.subheader("Class Distribution")
    if diagnostics['class_distribution']:
        dist_df = pd.DataFrame(diagnostics['class_distribution']).T.reset_index()
        dist_df.columns = ['Class label', 'Count', 'Percentage']
        st.dataframe(dist_df, use_container_width=True)
    else:
        st.warning("Could not calculate class distribution (verify target column setting).")
        
    st.subheader("Data Preview")
    st.markdown("#### First 5 rows")
    st.dataframe(df.head(5), use_container_width=True)
    st.markdown("#### Last 5 rows")
    st.dataframe(df.tail(5), use_container_width=True)


# ==========================================
# PAGE: EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================
elif selected_page == "Exploratory Data Analysis":
    st.title("📊 Exploratory Data Analysis (EDA) Dashboard")
    st.markdown("---")
    
    # Perform EDA on cleaned text if available, otherwise raw text
    text_to_analyze = text_col
    
    col1, col2 = st.columns(2)
    with col1:
        fig_dist = plot_sentiment_distribution(df, target_col)
        st.plotly_chart(fig_dist, use_container_width=True)
    with col2:
        fig_pie = plot_sentiment_pie(df, target_col)
        st.plotly_chart(fig_pie, use_container_width=True)
        
    col1, col2 = st.columns(2)
    with col1:
        fig_len = plot_text_length_distribution(df, text_to_analyze, target_col)
        st.plotly_chart(fig_len, use_container_width=True)
    with col2:
        fig_word = plot_word_count_distribution(df, text_to_analyze, target_col)
        st.plotly_chart(fig_word, use_container_width=True)
        
    st.subheader("N-gram Analysis")
    col1, col2, col3 = st.columns(3)
    
    # Preprocess corpus for ngrams so it's clean and stopword-free
    preprocessor = TextPreprocessor(use_stemming=False, use_lemmatization=True)
    cleaned_corpus = df[text_col].apply(lambda x: preprocessor.preprocess_single(x)['final_text']).tolist()
    
    with col1:
        df_uni = get_top_ngrams(cleaned_corpus, ngram_range=(1, 1), top_n=15)
        if not df_uni.empty:
            fig_uni = plot_ngram_frequency(df_uni, "Top Unigrams (Single Words)")
            st.plotly_chart(fig_uni, use_container_width=True)
        else:
            st.info("No unigrams found.")
    with col2:
        df_bi = get_top_ngrams(cleaned_corpus, ngram_range=(2, 2), top_n=15)
        if not df_bi.empty:
            fig_bi = plot_ngram_frequency(df_bi, "Top Bigrams (Two Words)")
            st.plotly_chart(fig_bi, use_container_width=True)
        else:
            st.info("No bigrams found.")
    with col3:
        df_tri = get_top_ngrams(cleaned_corpus, ngram_range=(3, 3), top_n=15)
        if not df_tri.empty:
            fig_tri = plot_ngram_frequency(df_tri, "Top Trigrams (Three Words)")
            st.plotly_chart(fig_tri, use_container_width=True)
        else:
            st.info("No trigrams found.")
            
    st.subheader("Word Cloud Visualization")
    
    # Split text into positive and negative sets
    unique_classes = df[target_col].unique()
    pos_class = [c for c in unique_classes if 'pos' in str(c).lower() or '1' in str(c).lower()]
    pos_class = pos_class[0] if pos_class else unique_classes[0]
    
    pos_text = " ".join(df[df[target_col] == pos_class][text_col].dropna().astype(str))
    neg_text = " ".join(df[df[target_col] != pos_class][text_col].dropna().astype(str))
    all_text = " ".join(df[text_col].dropna().astype(str))
    
    # Preprocess texts to exclude stopwords for clean clouds
    pos_text_clean = preprocessor.preprocess_single(pos_text)['final_text']
    neg_text_clean = preprocessor.preprocess_single(neg_text)['final_text']
    all_text_clean = preprocessor.preprocess_single(all_text)['final_text']
    
    tab1, tab2, tab3 = st.tabs(["All Reviews", "Positive Reviews Only", "Negative Reviews Only"])
    with tab1:
        fig_wc_all = generate_wordcloud_figure(all_text_clean, "Word Cloud - All Reviews", 'viridis')
        st.pyplot(fig_wc_all)
    with tab2:
        fig_wc_pos = generate_wordcloud_figure(pos_text_clean, "Word Cloud - Positive", 'summer')
        st.pyplot(fig_wc_pos)
    with tab3:
        fig_wc_neg = generate_wordcloud_figure(neg_text_clean, "Word Cloud - Negative", 'autumn')
        st.pyplot(fig_wc_neg)


# ==========================================
# PAGE: TEXT PREPROCESSING PIPELINE
# ==========================================
elif selected_page == "Text Preprocessing":
    st.title("⚙️ NLP Preprocessing Pipeline Configurator")
    st.markdown("---")
    
    st.subheader("Preprocessing Parameters")
    
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Text Cleaning Filters:**")
        lowercase = st.checkbox("Convert to Lowercase", value=st.session_state.lowercase)
        remove_html = st.checkbox("Remove HTML Tags", value=st.session_state.remove_html)
        remove_urls = st.checkbox("Remove URLs", value=st.session_state.remove_urls)
        remove_emojis = st.checkbox("Remove Emojis", value=st.session_state.remove_emojis)
        remove_punctuation = st.checkbox("Remove Punctuation", value=st.session_state.remove_punctuation)
        remove_numbers = st.checkbox("Remove Numbers", value=st.session_state.remove_numbers)
        remove_whitespace = st.checkbox("Normalize Whitespaces", value=st.session_state.remove_whitespace)
        remove_special = st.checkbox("Remove Special Characters", value=st.session_state.remove_special)
        
    with col2:
        st.write("**Normalization & Vocabulary Filters:**")
        remove_stopwords = st.checkbox("Remove Stopwords (NLTK English)", value=st.session_state.remove_stopwords)
        normalization = st.selectbox(
            "Select Normalization (Stemming / Lemmatization):", 
            ["Lemmatization", "Stemming", "None"],
            index=["Lemmatization", "Stemming", "None"].index(st.session_state.normalization)
        )
        
        # Save to session state
        st.session_state.lowercase = lowercase
        st.session_state.remove_html = remove_html
        st.session_state.remove_urls = remove_urls
        st.session_state.remove_emojis = remove_emojis
        st.session_state.remove_punctuation = remove_punctuation
        st.session_state.remove_numbers = remove_numbers
        st.session_state.remove_whitespace = remove_whitespace
        st.session_state.remove_special = remove_special
        st.session_state.remove_stopwords = remove_stopwords
        st.session_state.normalization = normalization
        
    st.markdown("---")
    
    # Preprocessing Preview Widget
    st.subheader("Interactive Preprocessing Preview")
    preview_input = st.text_area(
        "Enter sample review text to preview the cleaning process:", 
        "This movie was <b>ABSOLUTELY AMAZING</b>!!! I loved it 😊. Watch it at https://imdb.com/title/12345/ or call 1-800-MOVIES."
    )
    
    stem_toggle = (normalization == "Stemming")
    lem_toggle = (normalization == "Lemmatization")
    
    preprocessor = TextPreprocessor(
        use_stemming=stem_toggle,
        use_lemmatization=lem_toggle,
        remove_stopwords=remove_stopwords
    )
    
    preview_res = preprocessor.preprocess_single(
        preview_input,
        lowercase=lowercase, remove_html=remove_html, remove_urls=remove_urls,
        remove_emojis=remove_emojis, remove_punctuation=remove_punctuation,
        remove_numbers=remove_numbers, remove_whitespace=remove_whitespace,
        remove_special=remove_special
    )
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**Original Text:**")
        st.write(preview_res['original'])
    with col2:
        st.markdown("**Cleaned Text:**")
        st.write(preview_res['cleaned'])
    with col3:
        st.markdown("**Tokens generated (after Stopwords & Normalization):**")
        st.write(preview_res['tokens'])
        
    st.markdown("---")
    
    # Process Dataset Button
    st.subheader("Process Full Loaded Dataset")
    st.write(
        "Apply these cleaning and tokenization configurations across the entire loaded dataset. "
        "This step prepares the clean tokens necessary for the vectorizers."
    )
    
    if st.button("Apply Preprocessing to Dataset"):
        with st.spinner("Processing dataset..."):
            cleaned_series = preprocessor.preprocess_series(
                df[text_col],
                lowercase=lowercase, remove_html=remove_html, remove_urls=remove_urls,
                remove_emojis=remove_emojis, remove_punctuation=remove_punctuation,
                remove_numbers=remove_numbers, remove_whitespace=remove_whitespace,
                remove_special=remove_special
            )
            
            # Save preprocessed dataset in state
            cleaned_df = df.copy()
            cleaned_df['cleaned_review_text'] = cleaned_series
            st.session_state.cleaned_df = cleaned_df
            st.session_state.preprocessed = True
            st.success("Preprocessing completed successfully! You can inspect the feature engineering next.")
            
    if st.session_state.preprocessed and st.session_state.cleaned_df is not None:
        st.info("✅ Dataset currently holds preprocessed reviews.")
        st.markdown("#### Sample Cleaned Data View")
        st.dataframe(st.session_state.cleaned_df[[text_col, 'cleaned_review_text', target_col]].head(5), use_container_width=True)
        
        # Download Cleaned Data
        csv_data = st.session_state.cleaned_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Cleaned Dataset (CSV)",
            data=csv_data,
            file_name="cleaned_movie_reviews.csv",
            mime="text/csv"
        )


# ==========================================
# PAGE: FEATURE ENGINEERING
# ==========================================
elif selected_page == "Feature Engineering":
    st.title("⚡ Text Feature Engineering & Vectorization")
    st.markdown("---")
    
    # Verify preprocessing has been run
    if not st.session_state.preprocessed:
        st.warning("⚠️ Please complete the **Text Preprocessing** step first before tuning features.")
    else:
        st.subheader("Vectorization Settings")
        
        col1, col2 = st.columns(2)
        with col1:
            vectorizer_type = st.selectbox(
                "Select Text Vectorizer:",
                ["TF-IDF", "Count Vectorizer", "Word Embeddings (Placeholder)"],
                index=["TF-IDF", "Count Vectorizer", "Word Embeddings (Placeholder)"].index(st.session_state.vectorizer_type)
            )
            max_features = st.slider("Maximum Features (Vocabulary size limit):", 500, 10000, st.session_state.max_features, step=500)
            binary_tfidf = st.checkbox("Binary TF-IDF representation", value=st.session_state.binary_tfidf)
            
        with col2:
            min_df = st.number_input("Minimum Document Frequency (min_df):", 1, 100, st.session_state.min_df)
            max_df = st.slider("Maximum Document Frequency (max_df percentage):", 0.5, 1.0, st.session_state.max_df, step=0.05)
            
            ngram_options = ["Unigrams (1, 1)", "Unigrams & Bigrams (1, 2)", "Bigrams only (2, 2)", "Unigrams, Bigrams & Trigrams (1, 3)"]
            # Convert ngram range to match selection index
            current_range = st.session_state.ngram_range
            idx = 1
            if current_range == (1, 1): idx = 0
            elif current_range == (1, 2): idx = 1
            elif current_range == (2, 2): idx = 2
            elif current_range == (1, 3): idx = 3
            
            ngram_sel = st.selectbox("N-gram Range:", ngram_options, index=idx)
            
            # Map back to tuple
            if ngram_sel == "Unigrams (1, 1)": ngram_range = (1, 1)
            elif ngram_sel == "Unigrams & Bigrams (1, 2)": ngram_range = (1, 2)
            elif ngram_sel == "Bigrams only (2, 2)": ngram_range = (2, 2)
            else: ngram_range = (1, 3)
            
        # Save to state
        st.session_state.vectorizer_type = vectorizer_type
        st.session_state.max_features = max_features
        st.session_state.min_df = min_df
        st.session_state.max_df = max_df
        st.session_state.ngram_range = ngram_range
        st.session_state.binary_tfidf = binary_tfidf
        
        st.markdown("---")
        
        if vectorizer_type == "Word Embeddings (Placeholder)":
            st.info("ℹ️ Word Embeddings placeholder selected. Future releases will support Word2Vec and GloVe embeddings.")
        else:
            st.subheader("Fit Vectorizer & Analyze Sparse Matrix")
            if st.button("Generate Sparse Matrix"):
                with st.spinner("Fitting vectorizer..."):
                    fe = FeatureEngineer(
                        vectorizer_type=vectorizer_type,
                        max_features=max_features,
                        min_df=min_df,
                        max_df=max_df,
                        ngram_range=ngram_range,
                        binary=binary_tfidf
                    )
                    
                    corpus = st.session_state.cleaned_df['cleaned_review_text'].tolist()
                    try:
                        sparse_matrix = fe.fit_transform(corpus)
                        
                        # Store vectorizer
                        st.session_state.vectorizer = fe.vectorizer
                        
                        info = fe.get_features_info(sparse_matrix)
                        top_features_df = fe.get_top_features(sparse_matrix, top_n=20)
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            st.markdown("#### Vectorization Diagnostics")
                            st.write(f"**Vocabulary Size:** {info['vocabulary_size']} terms")
                            st.write(f"**Sparse Matrix Dimensions:** {info['dimensions'][0]} reviews x {info['dimensions'][1]} features")
                            st.write(f"**Matrix Non-Zero Density:** {info['density_percentage']}%")
                            
                        with col2:
                            st.markdown("#### Top Features (by Corpus Score Sum)")
                            st.dataframe(top_features_df, use_container_width=True)
                            
                    except Exception as e:
                        st.error(f"Failed to fit vectorizer. Please check frequency limits or corpus size. Error: {e}")


# ==========================================
# PAGE: MODEL TRAINING
# ==========================================
elif selected_page == "Model Training":
    st.title("🤖 Interactive Model Training")
    st.markdown("---")
    
    if not st.session_state.preprocessed:
        st.warning("⚠️ Please complete the **Text Preprocessing** step first before training models.")
    else:
        st.subheader("1. Data Splitting Settings")
        col1, col2, col3 = st.columns(3)
        with col1:
            train_test_ratio = st.slider("Test Set Split Ratio:", 0.1, 0.5, st.session_state.train_test_ratio, step=0.05)
        with col2:
            random_state = st.number_input("Random Seed (for reproducibility):", value=st.session_state.random_state)
        with col3:
            stratify_split = st.checkbox("Stratified Split (preserves class ratios)", value=st.session_state.stratify_split)
            
        st.session_state.train_test_ratio = train_test_ratio
        st.session_state.random_state = random_state
        st.session_state.stratify_split = stratify_split
        
        st.markdown("---")
        
        # Model hyperparameter inputs
        st.subheader("2. Classifier Hyperparameters")
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("### Model 1: Logistic Regression")
            lr_C = st.number_input("Regularization Strength (C):", min_value=0.01, max_value=100.0, value=1.0, step=0.5)
            lr_solver = st.selectbox("Solver:", ["lbfgs", "liblinear", "saga"])
            lr_max_iter = st.number_input("Max Iterations:", min_value=50, max_value=1000, value=100)
            lr_class_weight = st.selectbox("Class Weights:", [None, "balanced"])
            
        with col2:
            st.markdown("### Model 2: Multinomial Naive Bayes")
            nb_alpha = st.number_input("Laplace Smoothing Alpha:", min_value=0.01, max_value=10.0, value=1.0, step=0.1)
            nb_tune = st.checkbox("GridSearchCV Automatic Tuning (alpha selection)", value=False)
            
        st.markdown("---")
        
        # Train Trigger
        st.subheader("3. Execute ML Pipelines")
        st.write("Construct Scikit-learn Pipelines with preprocessors and vectorizers, fit them, and save versioned models.")
        
        if st.button("Train Models"):
            with st.spinner("Splitting data and training estimators..."):
                # 1. Split data
                X_train, X_test, y_train, y_test = perform_data_split(
                    st.session_state.cleaned_df,
                    text_col=text_col,
                    target_col=target_col,
                    test_size=train_test_ratio,
                    random_state=random_state,
                    stratify=stratify_split
                )
                
                # Store split data to session state
                st.session_state.X_train = X_train
                st.session_state.X_test = X_test
                st.session_state.y_train = y_train
                st.session_state.y_test = y_test
                
                # 2. Re-create Vectorizer using settings
                fe = FeatureEngineer(
                    vectorizer_type=st.session_state.vectorizer_type,
                    max_features=st.session_state.max_features,
                    min_df=st.session_state.min_df,
                    max_df=st.session_state.max_df,
                    ngram_range=st.session_state.ngram_range,
                    binary=st.session_state.binary_tfidf
                )
                
                # Fit on training data
                fe.fit_transform(X_train.tolist())
                st.session_state.vectorizer = fe.vectorizer
                
                # Preprocessing configs
                prep_config = {
                    'use_stemming': (st.session_state.normalization == "Stemming"),
                    'use_lemmatization': (st.session_state.normalization == "Lemmatization"),
                    'remove_stopwords': st.session_state.remove_stopwords,
                    'lowercase': st.session_state.lowercase,
                    'remove_html': st.session_state.remove_html,
                    'remove_urls': st.session_state.remove_urls,
                    'remove_emojis': st.session_state.remove_emojis,
                    'remove_punctuation': st.session_state.remove_punctuation,
                    'remove_numbers': st.session_state.remove_numbers,
                    'remove_whitespace': st.session_state.remove_whitespace,
                    'remove_special': st.session_state.remove_special
                }
                
                # 3. Train Logistic Regression
                lr_clf = get_logistic_regression_model(C=lr_C, solver=lr_solver, max_iter=lr_max_iter, class_weight=lr_class_weight)
                lr_vectorizer = FeatureEngineer(
                    vectorizer_type=st.session_state.vectorizer_type,
                    max_features=st.session_state.max_features,
                    min_df=st.session_state.min_df,
                    max_df=st.session_state.max_df,
                    ngram_range=st.session_state.ngram_range,
                    binary=st.session_state.binary_tfidf
                ).fit_transform(X_train.tolist()) # We need fitted vectorizer for pipeline training
                
                # Create pipeline
                from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
                if st.session_state.vectorizer_type == 'TF-IDF':
                    pipe_vec = TfidfVectorizer(max_features=st.session_state.max_features, min_df=st.session_state.min_df, max_df=st.session_state.max_df, ngram_range=st.session_state.ngram_range, binary=st.session_state.binary_tfidf)
                else:
                    pipe_vec = CountVectorizer(max_features=st.session_state.max_features, min_df=st.session_state.min_df, max_df=st.session_state.max_df, ngram_range=st.session_state.ngram_range, binary=st.session_state.binary_tfidf)
                
                lr_pipe, lr_train_time = build_and_train_pipeline(lr_clf, pipe_vec, X_train, y_train, prep_config)
                st.session_state.lr_model = lr_pipe
                
                # Evaluate Logistic Regression
                lr_eval = evaluate_model(lr_pipe, X_test, y_test)
                lr_eval['training_time'] = lr_train_time
                st.session_state.model_metrics['logistic_regression'] = lr_eval
                
                # 4. Train Naive Bayes
                # Fit vectors for tuning search if enabled
                X_train_vec = st.session_state.vectorizer.transform(X_train.tolist())
                nb_clf = get_naive_bayes_model(alpha=nb_alpha, tune_hyperparameters=nb_tune, X_train_vec=X_train_vec, y_train=y_train)
                
                if st.session_state.vectorizer_type == 'TF-IDF':
                    pipe_vec_nb = TfidfVectorizer(max_features=st.session_state.max_features, min_df=st.session_state.min_df, max_df=st.session_state.max_df, ngram_range=st.session_state.ngram_range, binary=st.session_state.binary_tfidf)
                else:
                    pipe_vec_nb = CountVectorizer(max_features=st.session_state.max_features, min_df=st.session_state.min_df, max_df=st.session_state.max_df, ngram_range=st.session_state.ngram_range, binary=st.session_state.binary_tfidf)
                
                nb_pipe, nb_train_time = build_and_train_pipeline(nb_clf, pipe_vec_nb, X_train, y_train, prep_config)
                st.session_state.nb_model = nb_pipe
                
                # Evaluate Naive Bayes
                nb_eval = evaluate_model(nb_pipe, X_test, y_test)
                nb_eval['training_time'] = nb_train_time
                st.session_state.model_metrics['naive_bayes'] = nb_eval
                
                # Save models to saved_models dir
                save_model_artifact(lr_pipe, 'logistic_regression', lr_eval)
                save_model_artifact(nb_pipe, 'naive_bayes', nb_eval)
                
                st.success("Trained models, computed metrics, and saved artifacts successfully!")


# ==========================================
# PAGE: MODEL EVALUATION
# ==========================================
elif selected_page == "Model Evaluation":
    st.title("🎯 Model Evaluation & Visualizations")
    st.markdown("---")
    
    if not st.session_state.model_metrics:
        st.warning("⚠️ No trained models found. Please configure and run training on the **Model Training** page first.")
    else:
        # Side-by-side metric comparison
        st.subheader("Model Metrics Comparison")
        comparison_df = compare_models(st.session_state.model_metrics)
        
        # Add Training time to the comparison table
        training_times = []
        for model_name in comparison_df['Model']:
            key = model_name.replace(' ', '_').lower()
            training_times.append(st.session_state.model_metrics[key].get('training_time', 0.0))
        comparison_df['Training Time (s)'] = training_times
        
        # Format percentages and times
        display_df = comparison_df.copy()
        for col in ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']:
            if col in display_df.columns:
                display_df[col] = display_df[col].apply(lambda x: f"{x*100:.2f}%" if pd.notnull(x) else "N/A")
        
        st.dataframe(display_df, use_container_width=True)
        
        # Plot metric comparison
        fig_metrics = plot_metric_comparison(comparison_df)
        st.plotly_chart(fig_metrics, use_container_width=True)
        
        # Details per model
        st.subheader("Model-Specific Diagnostic Visualizations")
        selected_eval_model = st.selectbox("Choose Model to Inspect:", ["Logistic Regression", "Naive Bayes"])
        model_key = selected_eval_model.replace(' ', '_').lower()
        eval_metrics = st.session_state.model_metrics.get(model_key, {})
        
        if eval_metrics:
            # Classification Report
            st.markdown("#### Classification Report")
            st.text(eval_metrics['classification_report_str'])
            
            # Confusion Matrix and ROC Curve
            col1, col2 = st.columns(2)
            with col1:
                cm = np.array(eval_metrics['confusion_matrix'])
                classes = eval_metrics['classes']
                fig_cm = plot_confusion_matrix_heatmap(cm, classes)
                st.plotly_chart(fig_cm, use_container_width=True)
            with col2:
                roc_data = eval_metrics['roc_data']
                auc = eval_metrics.get('roc_auc')
                fig_roc = plot_roc_curve(roc_data, auc)
                st.plotly_chart(fig_roc, use_container_width=True)
                
            # Precision Recall Curve
            col1, col2 = st.columns(2)
            with col1:
                pr_data = eval_metrics['pr_data']
                fig_pr = plot_pr_curve(pr_data)
                st.plotly_chart(fig_pr, use_container_width=True)
            with col2:
                # Feature Importance Coefficients for Logistic Regression or Naive Bayes log odds
                pipe = st.session_state.lr_model if model_key == 'logistic_regression' else st.session_state.nb_model
                top_pos, top_neg = get_global_feature_importance(pipe, model_key, top_n=15)
                
                if top_pos is not None:
                    # Combine pos and neg into one DF for plotting
                    importance_df = pd.concat([top_pos, top_neg]).sort_values(by='importance', ascending=False)
                    fig_importance = plot_feature_importance_plotly(importance_df, f"Global Feature Importance - Top Words in {selected_eval_model}")
                    st.plotly_chart(fig_importance, use_container_width=True)


# ==========================================
# PAGE: SENTIMENT PREDICTION (REAL-TIME)
# ==========================================
elif selected_page == "Sentiment Prediction":
    st.title("🔮 Real-Time Sentiment Prediction")
    st.markdown("---")
    
    if st.session_state.lr_model is None and st.session_state.nb_model is None:
        st.warning("⚠️ No active trained models found. Please train models on the **Model Training** page first.")
    else:
        # Model Selection for Prediction
        models_available = {}
        if st.session_state.lr_model: models_available["Logistic Regression"] = (st.session_state.lr_model, "logistic_regression")
        if st.session_state.nb_model: models_available["Naive Bayes"] = (st.session_state.nb_model, "naive_bayes")
        
        pred_model_name = st.selectbox("Select Model for prediction:", list(models_available.keys()))
        pipeline, model_type = models_available[pred_model_name]
        
        st.subheader("Input Movie Review")
        
        # Direct Input or File Upload
        input_type = st.radio("Choose Input Method:", ["Manual Text Review", "Upload Text (.txt) File"])
        
        text_input = ""
        if input_type == "Manual Text Review":
            text_input = st.text_area("Enter your movie review here:", "This movie was absolutely fantastic and beautifully directed.")
        else:
            uploaded_txt = st.file_uploader("Upload review txt file", type=["txt"])
            if uploaded_txt is not None:
                text_input = uploaded_txt.read().decode("utf-8")
                st.success("Text file loaded.")
                
        if st.button("Classify Review"):
            if not text_input.strip():
                st.warning("Please enter text first.")
            else:
                with st.spinner("Classifying..."):
                    # Single predict
                    res = predict_single(pipeline, text_input, model_type)
                    
                    st.markdown("### Prediction Results")
                    
                    label = res['prediction']
                    conf = res['confidence'] * 100
                    
                    if 'pos' in label.lower() or '1' in label:
                        st.markdown(f'<div class="pred-pos">Prediction: POSITIVE ({conf:.2f}% Confidence)</div>', unsafe_allow_html=True)
                    else:
                        st.markdown(f'<div class="pred-neg">Prediction: NEGATIVE ({conf:.2f}% Confidence)</div>', unsafe_allow_html=True)
                        
                    # Show bar of probability scores
                    st.write("**Probability Scores:**")
                    for cls_label, score in res['probabilities'].items():
                        st.write(f"- Class **{cls_label.upper()}**: {score * 100:.2f}%")
                        
                    st.markdown("---")
                    
                    # Explainable AI features
                    st.subheader("💡 Explainable AI - Why this prediction?")
                    explanation = explain_prediction(pipeline, text_input, model_type)
                    
                    st.markdown(explanation['explanation_text'])
                    
                    # Plot Local Feature Importances
                    pos_contrib = explanation['positive_contributors']
                    neg_contrib = explanation['negative_contributors']
                    
                    all_contrib = pos_contrib[:10] + neg_contrib[:10]
                    if all_contrib:
                        contrib_df = pd.DataFrame(all_contrib).sort_values(by='contribution', ascending=True)
                        contrib_df.columns = ['feature', 'tfidf', 'weight', 'importance']
                        
                        fig_local_importance = plot_feature_importance_plotly(contrib_df, "Word Influence on Prediction (Local Explanation)")
                        st.plotly_chart(fig_local_importance, use_container_width=True)


# ==========================================
# PAGE: BATCH PREDICTION
# ==========================================
elif selected_page == "Batch Prediction":
    st.title("📦 Batch Sentiment Predictions")
    st.markdown("---")
    
    if st.session_state.lr_model is None and st.session_state.nb_model is None:
        st.warning("⚠️ No active trained models found. Please train models on the **Model Training** page first.")
    else:
        models_available = {}
        if st.session_state.lr_model: models_available["Logistic Regression"] = st.session_state.lr_model
        if st.session_state.nb_model: models_available["Naive Bayes"] = st.session_state.nb_model
        
        batch_model_name = st.selectbox("Select Model for batch prediction:", list(models_available.keys()))
        pipeline = models_available[batch_model_name]
        
        st.subheader("Upload Batch CSV Dataset")
        st.write("Upload a CSV file containing movie reviews. The pipeline will automatically locate the text column and predict sentiments.")
        
        batch_file = st.file_uploader("Upload Batch CSV", type=["csv"])
        if batch_file is not None:
            try:
                batch_df = pd.read_csv(batch_file)
                st.success("Batch file uploaded successfully!")
                
                # Auto-detect text column
                batch_text_col, _ = detect_columns(batch_df)
                
                # Let user confirm column
                batch_text_col = st.selectbox("Select Text Column:", batch_df.columns, index=list(batch_df.columns).index(batch_text_col) if batch_text_col in batch_df.columns else 0)
                
                if st.button("Generate Predictions"):
                    with st.spinner("Processing batch predictions..."):
                        preds_df = predict_batch(pipeline, batch_df, batch_text_col)
                        
                        st.subheader("Prediction Results Preview")
                        st.dataframe(preds_df.head(10), use_container_width=True)
                        
                        # Generate Export Downloads
                        st.markdown("### Export Predictions")
                        col1, col2 = st.columns(2)
                        with col1:
                            # CSV download
                            csv_preds = preds_df.to_csv(index=False).encode('utf-8')
                            st.download_button(
                                label="📥 Download Predictions as CSV",
                                data=csv_preds,
                                file_name="batch_sentiment_predictions.csv",
                                mime="text/csv"
                            )
                        with col2:
                            # Excel download
                            excel_preds = export_predictions_excel(preds_df)
                            st.download_button(
                                label="📥 Download Predictions as Excel",
                                data=excel_preds,
                                file_name="batch_sentiment_predictions.xlsx",
                                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                            )
            except Exception as e:
                st.error(f"Error executing batch predictions: {e}")


# ==========================================
# PAGE: EXPORT REPORTS
# ==========================================
elif selected_page == "Export Reports":
    st.title("🖨️ Export Analysis Reports & Save Models")
    st.markdown("---")
    
    if not st.session_state.model_metrics:
        st.warning("⚠️ Please train models first before generating reports or exporting metrics.")
    else:
        st.subheader("1. Download Automated PDF Summary Report")
        st.write(
            "Compile dataset shapes, duplicate counts, missing properties, class distribution details, "
            "model evaluation scores, and sample predictions into a styled PDF."
        )
        
        # Build variables for report generator
        diag_info = get_data_diagnostics(df, text_col, target_col)
        comp_df = compare_models(st.session_state.model_metrics)
        best_name = best_model_name.replace('_', ' ').title()
        
        # Take some sample predictions
        sample_recs = []
        val_pipeline = st.session_state.lr_model if st.session_state.lr_model else st.session_state.nb_model
        
        # Predict on first 5 elements of dataset
        sample_subset = df.head(5)
        for _, row in sample_subset.iterrows():
            txt = row[text_col]
            pred_res = predict_single(val_pipeline, txt)
            sample_recs.append({
                'Review': txt,
                'Prediction': pred_res['prediction'],
                'Confidence Score': pred_res['confidence']
            })
            
        if st.button("Generate PDF Report"):
            with st.spinner("Generating ReportLab PDF document..."):
                try:
                    pdf_bytes = generate_pdf_report(diag_info, comp_df, best_name, sample_recs)
                    st.success("PDF generated successfully!")
                    st.download_button(
                        label="📥 Download PDF Summary Report",
                        data=pdf_bytes,
                        file_name="Movie_Sentiment_Analysis_Report.pdf",
                        mime="application/pdf"
                    )
                except Exception as e:
                    st.error(f"Failed to generate PDF Report: {e}")
                    
        st.markdown("---")
        
        st.subheader("2. Export Serialized Models")
        st.write(
            "Download Scikit-learn pipelines containing text cleaner transformers, tfidf vectorizers, "
            "and fitted estimators directly. These pipelines can be loaded anywhere using joblib for instant production inference."
        )
        
        # List files in saved_models directory
        st.markdown("#### Saved Models in Disk")
        versions = list_model_versions()
        
        if versions:
            ver_df = pd.DataFrame(versions)
            # Reorder
            ver_df = ver_df[['model', 'timestamp', 'filename']]
            st.dataframe(ver_df, use_container_width=True)
            
            # Select and Download Model
            selected_file = st.selectbox("Select model file to download:", [v['filename'] for v in versions])
            file_path = os.path.join(st.session_state.base_path, 'saved_models', selected_file)
            
            if os.path.exists(file_path):
                with open(file_path, "rb") as f:
                    model_bytes = f.read()
                    
                st.download_button(
                    label=f"📥 Download Model ({selected_file})",
                    data=model_bytes,
                    file_name=selected_file,
                    mime="application/octet-stream"
                )
        else:
            st.info("No saved model versions found on disk yet.")
