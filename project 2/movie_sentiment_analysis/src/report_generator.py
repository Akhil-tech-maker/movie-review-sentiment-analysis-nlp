import os
import io
import pandas as pd
from datetime import datetime

# ReportLab Imports
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch

# Color Palette for PDF (matches visual design)
PDF_PRIMARY = colors.HexColor('#1E3A8A')    # Deep Navy
PDF_SECONDARY = colors.HexColor('#0D9488')  # Teal
PDF_DARK = colors.HexColor('#1F2937')       # Dark Charcoal
PDF_LIGHT = colors.HexColor('#F3F4F6')      # Soft Gray
PDF_WHITE = colors.HexColor('#FFFFFF')
PDF_SUCCESS = colors.HexColor('#10B981')    # Emerald Green

def generate_pdf_report(dataset_info, comparison_df, best_model_name, sample_predictions, output_path=None):
    """
    Generates a professional PDF report containing the analysis summary, model comparisons, 
    and prediction diagnostics. Returns bytes if output_path is None, else saves to path.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        output_path or buffer,
        pagesize=letter,
        rightMargin=54, leftMargin=54, topMargin=54, bottomMargin=54
    )
    
    styles = getSampleStyleSheet()
    
    # Custom Typography Styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=24,
        leading=28,
        textColor=PDF_PRIMARY,
        alignment=0, # Left
        spaceAfter=15
    )
    
    subtitle_style = ParagraphStyle(
        'DocSubTitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=12,
        leading=16,
        textColor=PDF_SECONDARY,
        spaceAfter=30
    )
    
    h1_style = ParagraphStyle(
        'SectionH1',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=16,
        leading=20,
        textColor=PDF_PRIMARY,
        spaceBefore=18,
        spaceAfter=10,
        keepWithNext=True
    )
    
    body_style = ParagraphStyle(
        'BodyDark',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=10,
        leading=14,
        textColor=PDF_DARK,
        spaceAfter=8
    )
    
    bold_body_style = ParagraphStyle(
        'BodyDarkBold',
        parent=body_style,
        fontName='Helvetica-Bold'
    )
    
    th_style = ParagraphStyle(
        'TableHeader',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=9,
        leading=11,
        textColor=PDF_WHITE,
        alignment=1 # Center
    )
    
    td_style = ParagraphStyle(
        'TableCell',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=11,
        textColor=PDF_DARK
    )
    
    story = []
    
    # 1. Header / Title
    story.append(Paragraph("Movie Review Sentiment Analysis Report", title_style))
    story.append(Paragraph(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Environment: Production", subtitle_style))
    story.append(Spacer(1, 15))
    
    # 2. Executive Summary / Business Insights
    story.append(Paragraph("1. Executive Summary & Business Insights", h1_style))
    exec_text = (
        f"This report outlines the deployment and results of the Movie Sentiment Analysis classification project. "
        f"A total of two machine learning models (Logistic Regression and Multinomial Naive Bayes) were trained and "
        f"evaluated. The best performing model identified was <b>{best_model_name}</b>.<br/><br/>"
        f"<b>Business Insights:</b> Movie reviews represent rich unstructured feedback from customers. By classifying "
        f"sentiments automatically, studios, streaming platforms, and critics can aggregate opinions in real time. "
        f"This pipeline enables automatic filtering of high-performing features, highlighting what audiences "
        f"appreciate (e.g. positive keywords) and dislike (e.g. negative keywords), enabling data-driven creative decisions."
    )
    story.append(Paragraph(exec_text, body_style))
    story.append(Spacer(1, 15))
    
    # 3. Dataset Diagnostics
    story.append(Paragraph("2. Dataset Diagnostics Summary", h1_style))
    
    shape_str = f"<b>Dataset Shape:</b> {dataset_info.get('shape', (0, 0))[0]} rows, {dataset_info.get('shape', (0, 0))[1]} columns"
    dups_str = f"<b>Duplicate Rows:</b> {dataset_info.get('duplicate_rows', 0)}"
    missing_str = "<b>Missing Values:</b> " + ", ".join([f"{k}: {v}" for k, v in dataset_info.get('missing_values', {}).items()])
    
    story.append(Paragraph(shape_str, body_style))
    story.append(Paragraph(dups_str, body_style))
    story.append(Paragraph(missing_str, body_style))
    story.append(Spacer(1, 8))
    
    # Class Distribution Table
    class_dist = dataset_info.get('class_distribution', {})
    if class_dist:
        table_data = [[Paragraph("Sentiment Label", th_style), Paragraph("Count", th_style), Paragraph("Percentage", th_style)]]
        for label, stats in class_dist.items():
            table_data.append([
                Paragraph(str(label), td_style),
                Paragraph(str(stats['count']), td_style),
                Paragraph(f"{stats['percentage']}%", td_style)
            ])
            
        t = Table(table_data, colWidths=[2.5*inch, 2*inch, 2*inch])
        t.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), PDF_PRIMARY),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [PDF_LIGHT, PDF_WHITE]),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ('TOPPADDING', (0, 0), (-1, -1), 6),
        ]))
        story.append(t)
        
    story.append(Spacer(1, 15))
    
    # 4. Model Evaluation Results
    story.append(Paragraph("3. Model Performance Matrix", h1_style))
    story.append(Paragraph("Below is the side-by-side performance metrics comparison for the evaluated classifiers:", body_style))
    
    # Model comparison table
    model_headers = [Paragraph(col, th_style) for col in comparison_df.columns]
    comparison_table_data = [model_headers]
    
    for _, row in comparison_df.iterrows():
        row_cells = []
        for col in comparison_df.columns:
            val = row[col]
            if isinstance(val, float):
                if 'Time' in col:
                    cell_text = f"{val:.4f}s"
                else:
                    cell_text = f"{val*100:.2f}%"
            else:
                cell_text = str(val)
                
            # Highlight best model
            if col == 'Model' and str(val) == best_model_name:
                row_cells.append(Paragraph(f"<b>{cell_text} (Best)</b>", td_style))
            else:
                row_cells.append(Paragraph(cell_text, td_style))
        comparison_table_data.append(row_cells)
        
    col_widths = [1.8*inch] + [1.1*inch] * (len(comparison_df.columns) - 1)
    t_comp = Table(comparison_table_data, colWidths=col_widths)
    t_comp.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), PDF_SECONDARY),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [PDF_LIGHT, PDF_WHITE]),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(t_comp)
    story.append(Spacer(1, 15))
    
    # 5. Sample Predictions
    story.append(Paragraph("4. Sample Prediction Outputs", h1_style))
    story.append(Paragraph("A snapshot of the prediction engine outputs on sample reviews:", body_style))
    
    sample_headers = [
        Paragraph("Review Text Snippet", th_style), 
        Paragraph("Predicted Sentiment", th_style), 
        Paragraph("Confidence Score", th_style)
    ]
    sample_table_data = [sample_headers]
    
    for pred in sample_predictions[:5]:
        snippet = pred.get('Review', pred.get('review', ''))
        # Truncate snippet
        if len(snippet) > 80:
            snippet = snippet[:77] + "..."
            
        sentiment = pred.get('Prediction', pred.get('prediction', ''))
        confidence = pred.get('Confidence Score', pred.get('confidence', 1.0))
        
        # Color predicted label
        sent_color = PDF_SUCCESS if 'pos' in str(sentiment).lower() else PDF_DARK
        sent_text = f"<font color='{sent_color.hexval()}'><b>{str(sentiment).upper()}</b></font>"
        
        sample_table_data.append([
            Paragraph(snippet, td_style),
            Paragraph(sent_text, td_style),
            Paragraph(f"{confidence*100:.2f}%", td_style)
        ])
        
    t_sample = Table(sample_table_data, colWidths=[4*inch, 1.3*inch, 1.2*inch])
    t_sample.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), PDF_PRIMARY),
        ('ALIGN', (0, 0), (0, -1), 'LEFT'),
        ('ALIGN', (1, 0), (-1, -1), 'CENTER'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [PDF_LIGHT, PDF_WHITE]),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(t_sample)
    
    # Build document
    doc.build(story)
    
    if output_path is None:
        buffer.seek(0)
        return buffer.getvalue()
    return output_path

def export_predictions_excel(df_predictions):
    """
    Exports prediction results to a formatted Excel file in memory.
    """
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
        df_predictions.to_excel(writer, sheet_name='Sentiment Predictions', index=False)
        
        # Auto-adjust columns width and style header a bit
        workbook = writer.book
        worksheet = writer.sheets['Sentiment Predictions']
        
        for col in worksheet.columns:
            max_len = max(len(str(cell.value or '')) for cell in col)
            col_letter = col[0].column_letter
            # Cap the column width for long review texts
            width = min(max(max_len + 3, 10), 60)
            worksheet.column_dimensions[col_letter].width = width
            
    buffer.seek(0)
    return buffer.getvalue()
