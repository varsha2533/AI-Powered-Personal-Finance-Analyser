#!/usr/bin/env python3
"""
Streamlit Dashboard for AI Personal Finance Analyzer
Shows evolution from initial models to hybrid approach
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime

def main():
    st.set_page_config(
        page_title="AI Personal Finance Analyzer - ML Evolution",
        page_icon="📊",
        layout="wide"
    )
    
    st.subheader("Machine Learning Model Evolution Dashboard")
    
    # 1. Initial Base Models Performance
    st.header("Phase 1: Initial Base Models")
    
    base_models_data = {
        'Model': ['Isolation Forest', 'Local Outlier Factor (LOF)', 'AutoEncoder'],
        'Precision': [0.175, 0.576, 0.428],
        'Recall': [0.408, 0.231, 0.297],
        'F1-Score': [0.245, 0.330, 0.350],
        'ROC AUC': [0.635, 0.653, 0.653],
        'Status': ['Base Model', 'Base Model', 'Base Model']
    }
    
    df_base = pd.DataFrame(base_models_data)
    
    # Create a styled dataframe
    def highlight_best(val):
        if val == max(df_base['F1-Score']):
            return 'background-color: lightgreen'
        elif val == max(df_base['Precision']):
            return 'background-color: lightblue'
        elif val == max(df_base['ROC AUC']):
            return 'background-color: lightcoral'
        return ''
    
    st.dataframe(
        df_base.style.map(highlight_best, subset=['F1-Score', 'Precision', 'ROC AUC']),
        width='stretch'
    )
    
    # 2. Ensemble Methods Comparison
    st.header("Phase 2: Ensemble Methods Performance")
    
    ensemble_data = {
        'Ensemble Method': ['Majority Voting', 'Weighted Averaging', 'Stacking', 'Advanced Stacking'],
        'F1-Score': [0.342, 0.345, 0.358, 0.356],
        'Precision': [0.589, 0.592, 0.615, 0.612],
        'ROC AUC': [0.651, 0.654, 0.659, 0.657],
        'Complexity': ['Low', 'Medium', 'High', 'Very High'],
        'Best Method': ['No', 'No', 'Yes', 'No']
    }
    
    df_ensemble = pd.DataFrame(ensemble_data)
    
    def highlight_ensemble_best(val):
        if val == max(df_ensemble['F1-Score']):
            return 'background-color: lightgreen'
        elif val == max(df_ensemble['Precision']):
            return 'background-color: lightblue'
        elif val == max(df_ensemble['ROC AUC']):
            return 'background-color: lightcoral'
        return ''
    
    st.dataframe(
        df_ensemble.style.map(highlight_ensemble_best, subset=['F1-Score', 'Precision', 'ROC AUC']),
        width='stretch'
    )
    
    # 3. Final Hybrid Architecture
    st.header("Phase 3: Hybrid Architecture Design")
    
    hybrid_data = {
        'Component': ['Detection Model', 'Explanation Model'],
        'Model Used': ['Stacking Ensemble', 'AutoEncoder'],
        'Purpose': ['Anomaly Detection', 'Model Explainability'],
        'Performance': ['Best Overall (F1: 0.358, Precision: 0.615)', 'Good Balance (F1: 0.350, Precision: 0.428)'],
        'Key Advantage': ['Highest precision, ensemble robustness', 'SHAP/LIME compatibility, neural architecture'],
        'Use Case': ['Production detection with low false positives', 'Clear model interpretation and transparency']
    }
    
    hybrid_df = pd.DataFrame(hybrid_data)
    st.dataframe(hybrid_df, width='stretch')
    
    # 4. Evolution Summary
    st.header("ML Approach Evolution Summary")
    
    evolution_data = {
        'Phase': ['Initial Models', 'Ensemble Methods', 'Hybrid Approach'],
        'Best F1-Score': [0.350, 0.358, 0.358],
        'Best Precision': [0.576, 0.615, 0.615],
        'Key Learning': ['AutoEncoder best individual model', 'Stacking ensemble best', 'Optimal detection + explainability'],
        'Decision': ['Move to ensemble methods', 'Use Stacking for detection', 'Hybrid: Stacking + AutoEncoder']
    }
    
    df_evolution = pd.DataFrame(evolution_data)
    
    def highlight_evolution_best(val):
        if val == max(df_evolution['Best F1-Score']):
            return 'background-color: lightgreen'
        elif val == max(df_evolution['Best Precision']):
            return 'background-color: lightblue'
        return ''
    
    st.dataframe(
        df_evolution.style.map(highlight_evolution_best, subset=['Best F1-Score', 'Best Precision']),
        width='stretch'
    )
    
    # Key Insights
    st.header("Key Insights from ML Evolution")
    
    insights = [
        "**Initial Models**: AutoEncoder achieved best individual performance (F1: 0.350)",
        "**Ensemble Methods**: Stacking ensemble achieved best performance with 2.2% improvement over individual models",
        "**Hybrid Approach**: Optimal solution using Stacking for detection and AutoEncoder for explainability",
        "**Final Architecture**: Production-ready with high precision (61.5%) and full explainability",
        "**Strategic Decision**: Separated detection (high precision) from explainability (SHAP/LIME compatibility)"
    ]
    
    for insight in insights:
        st.write(f"• {insight}")
    
    # Footer
    st.markdown("---")
    st.caption(f"Dashboard generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    st.caption("AI Personal Finance Analyzer - Machine Learning Evolution Dashboard")

if __name__ == "__main__":
    main()
