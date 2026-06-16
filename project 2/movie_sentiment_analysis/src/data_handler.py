import os
import pandas as pd
import numpy as np

def detect_columns(df):
    """
    Automatically detects the text and target columns in a DataFrame.
    """
    columns = df.columns.tolist()
    text_col = None
    target_col = None
    
    # Try common names for text column
    text_candidates = ['review', 'text', 'content', 'comment', 'body', 'message', 'sentence']
    for cand in text_candidates:
        matches = [col for col in columns if cand in col.lower()]
        if matches:
            text_col = matches[0]
            break
            
    # Try common names for target/sentiment column
    target_candidates = ['sentiment', 'label', 'target', 'class', 'category', 'rating', 'opinion']
    for cand in target_candidates:
        matches = [col for col in columns if cand in col.lower()]
        if matches:
            target_col = matches[0]
            break
            
    # If not found by name, scan data types and properties
    if not text_col:
        # Find object/string columns, pick the one with longest average string length
        string_cols = []
        for col in columns:
            if df[col].dtype == 'object':
                # Calculate mean length of non-null values
                mean_len = df[col].dropna().astype(str).str.len().mean()
                if mean_len > 10:  # arbitrary threshold for text content
                    string_cols.append((col, mean_len))
        if string_cols:
            # Sort by average length descending
            string_cols.sort(key=lambda x: x[1], reverse=True)
            text_col = string_cols[0][0]
            
    if not target_col:
        # Find columns with low cardinality (usually 2 for binary classification)
        cardinality_cols = []
        for col in columns:
            if col != text_col:
                n_unique = df[col].nunique()
                if 1 < n_unique <= 5:  # typically 2 classes
                    cardinality_cols.append((col, n_unique))
        if cardinality_cols:
            target_col = cardinality_cols[0][0]
            
    # Fallbacks if still none found
    if not text_col and len(columns) > 0:
        text_col = columns[0]
    if not target_col and len(columns) > 1:
        target_col = columns[1] if columns[1] != text_col else (columns[0] if len(columns) > 1 else None)
        
    return text_col, target_col

def get_data_diagnostics(df, text_col, target_col):
    """
    Computes statistics of the loaded dataset.
    """
    diagnostics = {
        'shape': df.shape,
        'dtypes': df.dtypes.astype(str).to_dict(),
        'missing_values': df.isnull().sum().to_dict(),
        'duplicate_rows': int(df.duplicated().sum()),
    }
    
    if target_col and target_col in df.columns:
        class_dist = df[target_col].value_counts().to_dict()
        class_pct = df[target_col].value_counts(normalize=True).to_dict()
        diagnostics['class_distribution'] = {
            cls: {'count': int(count), 'percentage': round(class_pct[cls] * 100, 2)}
            for cls, count in class_dist.items()
        }
    else:
        diagnostics['class_distribution'] = {}
        
    return diagnostics

def load_dataset(file_path):
    """
    Loads dataset from CSV file.
    """
    try:
        df = pd.read_csv(file_path)
        return df
    except Exception as e:
        raise ValueError(f"Failed to read CSV file: {str(e)}")

def generate_sample_dataset(data_dir_path):
    """
    Generates a high-quality sample movie reviews dataset (approx 100 entries)
    with clear positive/negative review patterns.
    """
    os.makedirs(data_dir_path, exist_ok=True)
    file_path = os.path.join(data_dir_path, 'sample_movie_reviews.csv')
    
    if os.path.exists(file_path):
        return file_path
        
    reviews = [
        # Positive Reviews
        ("This movie was an absolute masterpiece! The acting was superb, and the screenplay was brilliant.", "positive"),
        ("I loved every single second of this film. Truly spectacular and moving.", "positive"),
        ("An amazing cinematic experience. A brilliant story with stunning visuals.", "positive"),
        ("Perfect directing, incredible soundtrack, and emotional performances. Must watch!", "positive"),
        ("The cinematography is breathtaking. It's one of the best movies of the decade.", "positive"),
        ("I went in with low expectations but was completely blown away. Outstanding film.", "positive"),
        ("Highly recommended! A heartwarming story that kept me entertained from start to finish.", "positive"),
        ("The cast did a phenomenal job. Extremely engaging, emotional, and satisfying.", "positive"),
        ("A beautiful film about love, hope, and resilience. Simply wonderful.", "positive"),
        ("Great character development and an unexpected twist at the end. Terrific film.", "positive"),
        ("An excellent movie that teaches valuable life lessons. Entertaining and deep.", "positive"),
        ("Wow! I am speechless. The storytelling is so powerful and genuine.", "positive"),
        ("A fun, action-packed adventure that is perfect for the entire family. Loved it!", "positive"),
        ("Hilarious, witty, and exceptionally written. The comedy timing is perfect.", "positive"),
        ("It represents the peak of filmmaking. A visual and narrative masterpiece.", "positive"),
        ("A brilliant portrayal of historical events. Fascinating and educational.", "positive"),
        ("A charming romantic comedy that will make you smile throughout. Delightful chemistry.", "positive"),
        ("A thrilling ride! The suspense was intense and kept me on the edge of my seat.", "positive"),
        ("A classic! I have watched it multiple times and it never gets old.", "positive"),
        ("Incredibly creative and original. The director did a fantastic job.", "positive"),
        ("Fantastic acting by the lead actress. She deserves an Oscar for this role.", "positive"),
        ("The visual effects were mind-blowing. Visually stunning and fast-paced.", "positive"),
        ("A thought-provoking movie that stays with you long after the credits roll.", "positive"),
        ("An absolute joy to watch. It's uplifting, inspiring, and beautifully filmed.", "positive"),
        ("A highly entertaining and energetic film. The pacing was absolutely perfect.", "positive"),
        ("Very touching story. It made me laugh, cry, and think. Masterful direction.", "positive"),
        ("Superb performance by the entire cast. The writing was sharp and smart.", "positive"),
        ("An exceptional movie that breaks new ground. A true work of art.", "positive"),
        ("Brilliant plot, fantastic execution, and awesome sound design.", "positive"),
        ("Simply amazing. I enjoyed every moment of it and would watch it again.", "positive"),
        ("An incredible journey. The emotional depth of this movie is outstanding.", "positive"),
        ("Very satisfying ending. It wrapped up the plot perfectly and beautifully.", "positive"),
        ("The music score was outstanding. It added so much depth to the scenes.", "positive"),
        ("A clever and gripping detective story. Kept me guessing until the very end.", "positive"),
        ("Very refreshing to see such a unique perspective. Great script and actors.", "positive"),
        ("An absolute triumph of cinema. A beautiful and unforgettable experience.", "positive"),
        ("A wonderful escape. It was magical, inspiring, and full of heart.", "positive"),
        ("Phenomenal writing and editing. It is a masterpiece in every sense.", "positive"),
        ("A heartwarming tale that leaves you feeling great. Highly recommended.", "positive"),
        ("The actors had amazing chemistry. A truly wonderful romantic drama.", "positive"),
        ("Spectacular cinematography, great plot, and extremely memorable characters.", "positive"),
        ("The action sequences were incredible and very well choreographed.", "positive"),
        ("An inspiring story about overcoming obstacles. Extremely motivational.", "positive"),
        ("Simply delightful. A charming film with great humor and emotion.", "positive"),
        ("It's a masterpiece. A deep and emotionally resonant film.", "positive"),
        ("A brilliant and witty satire. The humor is sharp and intelligent.", "positive"),
        ("Highly entertaining. It exceeded all my expectations. Worth every penny.", "positive"),
        ("Beautifully written and wonderfully acted. A gem of a movie.", "positive"),
        ("A suspenseful, smart thriller with top-notch performances.", "positive"),
        ("I was thoroughly entertained. A fantastic movie with a great message.", "positive"),
        
        # Negative Reviews
        ("This movie was an absolute waste of time. Terrible acting and a boring plot.", "negative"),
        ("I hated this film. It was slow, tedious, and made absolutely no sense.", "negative"),
        ("A horrible cinematic experience. Terrible story with cheap visuals.", "negative"),
        ("Awful directing, annoying soundtrack, and flat performances. Avoid!", "negative"),
        ("The script is extremely weak. It is one of the worst movies I've ever seen.", "negative"),
        ("I went in with high expectations but was completely disappointed. Garbage film.", "negative"),
        ("Not recommended! A boring story that failed to keep me interested.", "negative"),
        ("The cast did a terrible job. Extremely boring, unconvincing, and frustrating.", "negative"),
        ("A pointless film about nothing. Completely uninspiring and waste of money.", "negative"),
        ("Poor character development and a predictable ending. Waste of talent.", "negative"),
        ("An awful movie that was hard to sit through. Cheesy dialogues and weak plot.", "negative"),
        ("Wow, that was bad. The storytelling is so messy and confusing.", "negative"),
        ("A loud, obnoxious action movie that is just mindless violence. Hated it.", "negative"),
        ("Unfunny, annoying, and poorly written. The jokes completely fell flat.", "negative"),
        ("It represents the worst of modern filmmaking. A CGI mess with zero plot.", "negative"),
        ("A highly inaccurate portrayal of historical events. Insulting and dull.", "negative"),
        ("A generic romantic comedy with zero chemistry between the leads. Boring.", "negative"),
        ("A boring thriller. There was no suspense and the plot was incredibly slow.", "negative"),
        ("Terrible! I fell asleep halfway through. It is extremely tedious.", "negative"),
        ("Incredibly unoriginal. A cheap copy of much better movies.", "negative"),
        ("Awful acting by the lead actor. His performance was stiff and lifeless.", "negative"),
        ("The special effects were laughably bad. Cheap green screens and bad CGI.", "negative"),
        ("A pretentious movie that tries too hard to be deep but ends up being silly.", "negative"),
        ("A complete mess. It's depressing, dull, and poorly constructed.", "negative"),
        ("A highly frustrating and exhausting film. The pacing was terrible.", "negative"),
        ("Such a disappointing story. It had potential but was executed terribly.", "negative"),
        ("Worst movie ever. The writing was childish and extremely lazy.", "negative"),
        ("An embarrassment of a movie. Avoid it at all costs.", "negative"),
        ("Stupid plot, horrible execution, and irritating sound design.", "negative"),
        ("Simply terrible. I regretted spending my time and money on this.", "negative"),
        ("An painful watch. The emotional scenes felt forced and artificial.", "negative"),
        ("Disastrous ending. It made no sense and ruined what little setup there was.", "negative"),
        ("The music score was annoying and loud. It distracted from the dialogue.", "negative"),
        ("A predictable detective story. I figured out the killer in the first five minutes.", "negative"),
        ("Extremely cliché. The movie relies on old tropes and offers nothing new.", "negative"),
        ("An absolute disaster. A waste of talent, time, and budget.", "negative"),
        ("A boring escape. It was dull, lifeless, and lacked any real charm.", "negative"),
        ("Abysmal writing and sloppy editing. A mess from start to finish.", "negative"),
        ("A frustrating film that leaves you annoyed. Do not watch.", "negative"),
        ("The actors had zero chemistry. Their romance felt forced and awkward.", "negative"),
        ("Horrible cinematography, thin plot, and instantly forgettable characters.", "negative"),
        ("The action sequences were poorly shot and highly chaotic.", "negative"),
        ("A depressing story about nothing. Extremely demotivating and sad.", "negative"),
        ("Simply bad. A cheap film with low-effort humor and no plot.", "negative"),
        ("It's a failure. A shallow and emotionally empty film.", "negative"),
        ("A failed attempt at satire. The humor is dumb and outdated.", "negative"),
        ("Highly disappointing. It fell short of all expectations. A total flop.", "negative"),
        ("Badly written and poorly acted. A waste of raw materials.", "negative"),
        ("A tedious, dumb thriller with amateur performances.", "negative"),
        ("I was thoroughly bored. A waste of a movie ticket.", "negative")
    ]
    
    df = pd.DataFrame(reviews, columns=['review', 'sentiment'])
    df.to_csv(file_path, index=False)
    return file_path
