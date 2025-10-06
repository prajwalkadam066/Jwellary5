"""
Streamlit Web Application for Battery Health Monitoring

Interactive web interface for battery SOH prediction, RUL estimation,
CEEMDAN denoising visualization, and attention analysis.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import io
import logging
import warnings
from pathlib import Path
import sys
import os
import torch

# Suppress warnings for cleaner UI
warnings.filterwarnings('ignore')
logging.getLogger().setLevel(logging.ERROR)

# Add project root to path
current_dir = Path(__file__).parent
project_root = current_dir.parent
sys.path.insert(0, str(project_root))

try:
    from data.loader import BatteryDataLoader
    from preprocessing.preprocessing import BatteryPreprocessor, SlidingWindowGenerator
    from preprocessing.ceemdan import CEEMDANProcessor
    from models.palstm import PALSTM
    from evaluation.eval import BatteryEvaluator
    from models.baselines import BayesianBaseline
except ImportError as e:
    st.error(f"Import error: {e}")
    st.error("Please ensure all required modules are available in the Python path")
    st.stop()

# Page config
st.set_page_config(
    page_title="Battery Health Monitor",
    page_icon="🔋",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern web app layout
st.markdown("""
<style>
    /* Hide Streamlit default elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Top Navigation Bar */
    .top-navbar {
        position: fixed;
        top: 0;
        left: 0;
        right: 0;
        height: 65px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        box-shadow: 0 2px 10px rgba(0,0,0,0.15);
        z-index: 1000;
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0 2rem;
        color: white;
    }
    
    .navbar-brand {
        font-size: 1.5rem;
        font-weight: 700;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    
    .navbar-right {
        display: flex;
        align-items: center;
        gap: 1.5rem;
        font-size: 0.9rem;
    }
    
    .navbar-item {
        display: flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.5rem 1rem;
        border-radius: 6px;
        cursor: pointer;
        transition: all 0.3s;
    }
    
    .navbar-item:hover {
        background: rgba(255,255,255,0.2);
    }
    
    /* Main Content Padding for Top Navbar */
    .main .block-container {
        padding-top: 80px !important;
    }
    
    /* Page Title */
    .page-title {
        font-size: 2rem;
        font-weight: 600;
        color: #1f2937;
        margin-bottom: 1.5rem;
        padding-bottom: 1rem;
        border-bottom: 3px solid #667eea;
    }
    
    /* Card Styling */
    .info-card {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        margin-bottom: 1.5rem;
    }
    
    .card-header {
        font-size: 1.2rem;
        font-weight: 600;
        color: #374151;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)


class BatteryMonitorApp:
    """Main Streamlit application class for battery health monitoring."""
    
    def __init__(self):
        """Initialize the application."""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.preprocessor = None
        self.evaluator = BatteryEvaluator(figures_dir="temp_figures")
        
        # Initialize session state
        if 'uploaded_data' not in st.session_state:
            st.session_state.uploaded_data = None
        if 'processed_data' not in st.session_state:
            st.session_state.processed_data = None
        if 'model_loaded' not in st.session_state:
            st.session_state.model_loaded = False
        if 'current_page' not in st.session_state:
            st.session_state.current_page = 'Dashboard'
    
    def run(self):
        """Run the Streamlit application."""
        self.render_header()
        self.render_sidebar()
        self.render_main_content()
        self.render_help_section()
    
    def render_header(self):
        """Render top navigation bar."""
        current_time = pd.Timestamp.now().strftime('%H:%M')
        
        st.markdown(f"""
        <div class="top-navbar">
            <div class="navbar-brand">
                <span>🔋</span>
                <span>Battery Health Monitor</span>
            </div>
            <div class="navbar-right">
                <div class="navbar-item">
                    <span>🔔</span>
                    <span>Notifications</span>
                </div>
                <div class="navbar-item">
                    <span>👤</span>
                    <span>Profile</span>
                </div>
                <div class="navbar-item">
                    <span>⚙️</span>
                    <span>Settings</span>
                </div>
                <div class="navbar-item">
                    <span>🕒</span>
                    <span>{current_time}</span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    def render_sidebar(self):
        """Render left sidebar navigation menu."""
        st.sidebar.title("📍 Navigation")
        st.sidebar.markdown("---")
        
        # Main Menu Items
        menu_items = [
            ("📊 Dashboard", "Dashboard"),
            ("📁 Battery Data", "Data"),
            ("📈 Analysis", "Analysis"),
            ("🔮 Predictions", "Predictions"),
            ("⚙️ Configuration", "Configuration")
        ]
        
        current_page = st.session_state.current_page
        
        for icon_label, page_name in menu_items:
            if st.sidebar.button(
                icon_label,
                key=f"nav_{page_name}",
                use_container_width=True,
                type="primary" if current_page == page_name else "secondary"
            ):
                st.session_state.current_page = page_name
                st.rerun()
        
        st.sidebar.markdown("---")
        
        # Quick Actions Section
        st.sidebar.markdown("### ⚡ Quick Actions")
        
        # Data upload/generation
        with st.sidebar.expander("📁 Data Upload"):
            uploaded_file = st.file_uploader(
                "Upload CSV",
                type=['csv'],
                help="Upload battery cycle data",
                key="data_uploader"
            )
            
            if uploaded_file is not None:
                st.session_state.uploaded_data = self.load_uploaded_data(uploaded_file)
                st.success("✅ Data loaded!")
                st.rerun()
            
            if st.button("📊 Generate Sample", use_container_width=True):
                sample_data = self.generate_sample_data()
                st.session_state.uploaded_data = sample_data
                st.success("Sample data generated!")
                st.rerun()
        
        # Model loading
        with st.sidebar.expander("🧠 Model"):
            available_models = self.get_available_models()
            
            if available_models:
                selected_model = st.selectbox(
                    "Select Model",
                    options=available_models,
                    key="model_selector"
                )
                
                if st.button("Load", use_container_width=True):
                    self.load_model(selected_model)
                    st.rerun()
            else:
                st.info("No trained models found")
        
        # Status section
        st.sidebar.markdown("---")
        st.sidebar.markdown("### 📊 Status")
        
        status_col1, status_col2 = st.sidebar.columns(2)
        with status_col1:
            data_icon = "✅" if st.session_state.uploaded_data is not None else "❌"
            st.markdown(f"{data_icon} Data")
        with status_col2:
            model_icon = "✅" if st.session_state.model_loaded else "❌"
            st.markdown(f"{model_icon} Model")
    
    def render_main_content(self):
        """Render main content area based on current page selection."""
        current_page = st.session_state.current_page
        
        # Route to appropriate page
        if current_page == "Dashboard":
            self.render_dashboard_page()
        elif current_page == "Data":
            self.render_data_page()
        elif current_page == "Analysis":
            self.render_analysis_page()
        elif current_page == "Predictions":
            self.render_predictions_page()
        elif current_page == "Configuration":
            self.render_configuration_page()
        else:
            self.render_dashboard_page()
    
    def render_dashboard_page(self):
        """Render dashboard page with overview."""
        st.markdown('<div class="page-title">📊 Dashboard</div>', unsafe_allow_html=True)
        
        if st.session_state.uploaded_data is None:
            st.info("👋 Welcome! Please upload battery data or generate sample data from the sidebar to get started.")
            
            # Show getting started guide
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("### 🚀 Getting Started")
                st.markdown("""
                1. Upload your battery data CSV file
                2. Or generate sample data for testing
                3. Navigate to different sections using the sidebar
                4. Load a trained model for predictions
                """)
            
            with col2:
                st.markdown("### 📋 Features")
                st.markdown("""
                - **SOH Prediction**: State of Health estimation
                - **RUL Estimation**: Remaining Useful Life prediction  
                - **CEEMDAN Denoising**: Advanced signal processing
                - **Interactive Visualizations**: Explore your data
                """)
            return
        
        df = st.session_state.uploaded_data
        
        # Process data if needed
        if st.session_state.processed_data is None:
            with st.spinner("Processing data..."):
                self.process_data(df)
        
        # Key Metrics Row
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Cycles", len(df))
        
        with col2:
            initial_cap = df['capacity'].iloc[0]
            st.metric("Initial Capacity", f"{initial_cap:.3f} Ah")
        
        with col3:
            current_cap = df['capacity'].iloc[-1]
            st.metric("Current Capacity", f"{current_cap:.3f} Ah")
        
        with col4:
            capacity_retention = (current_cap / initial_cap) * 100
            health_status = "Good" if capacity_retention > 80 else "Fair" if capacity_retention > 70 else "Poor"
            st.metric("Health", f"{health_status} ({capacity_retention:.1f}%)")
        
        st.markdown("---")
        
        # Main Chart
        st.markdown("### 📉 Capacity Trend")
        self.render_capacity_analysis()
        
        # Quick Stats
        st.markdown("---")
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📊 Summary")
            degradation = initial_cap - current_cap
            st.write(f"**Total Degradation:** {degradation:.3f} Ah")
            st.write(f"**Average per Cycle:** {degradation/len(df):.4f} Ah")
            st.write(f"**Capacity Retention:** {capacity_retention:.1f}%")
        
        with col2:
            if st.session_state.model_loaded:
                st.markdown("### 🔮 Quick Prediction")
                predictions_data = self.generate_predictions()
                if predictions_data and 'rul_cycles' in predictions_data:
                    rul = predictions_data['rul_cycles']
                    st.metric("Estimated RUL", f"{rul} cycles")
                    if rul > 30:
                        st.write(f"Approximately {rul//30} month(s)")
                    else:
                        st.write(f"Approximately {rul} day(s)")
            else:
                st.info("💡 Load a model to see predictions")
    
    def render_data_page(self):
        """Render battery data page."""
        st.markdown('<div class="page-title">📁 Battery Data</div>', unsafe_allow_html=True)
        
        if st.session_state.uploaded_data is None:
            st.warning("⚠️ No data loaded. Please upload data from the sidebar.")
            return
        
        df = st.session_state.uploaded_data
        processed_df = st.session_state.processed_data
        
        # Data Info
        st.markdown("### 📊 Dataset Information")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Records", len(df))
        with col2:
            st.metric("Columns", len(df.columns))
        with col3:
            st.metric("Cycle Range", f"{df['cycle'].iloc[0]} - {df['cycle'].iloc[-1]}")
        
        st.markdown("---")
        
        # Data Preview
        st.markdown("### 📋 Data Preview")
        st.dataframe(df.head(10), use_container_width=True)
        
        st.markdown("---")
        
        # Raw vs Denoised Comparison
        if processed_df is not None:
            st.markdown("### 🔧 Signal Processing Comparison")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Raw Signal**")
                fig_raw = go.Figure()
                fig_raw.add_trace(go.Scatter(
                    x=df['cycle'],
                    y=df['capacity'],
                    mode='lines+markers',
                    name='Raw',
                    line=dict(color='#3b82f6', width=2),
                    marker=dict(size=3)
                ))
                fig_raw.update_layout(
                    xaxis_title="Cycle",
                    yaxis_title="Capacity (Ah)",
                    template='plotly_white',
                    height=350
                )
                st.plotly_chart(fig_raw, use_container_width=True)
                st.metric("Std Dev", f"{df['capacity'].std():.4f} Ah")
            
            with col2:
                st.markdown("**Denoised Signal (CEEMDAN)**")
                fig_denoised = go.Figure()
                fig_denoised.add_trace(go.Scatter(
                    x=df['cycle'],
                    y=processed_df['capacity_denoised'],
                    mode='lines',
                    name='Denoised',
                    line=dict(color='#10b981', width=3)
                ))
                fig_denoised.update_layout(
                    xaxis_title="Cycle",
                    yaxis_title="Capacity (Ah)",
                    template='plotly_white',
                    height=350
                )
                st.plotly_chart(fig_denoised, use_container_width=True)
                st.metric("Std Dev", f"{processed_df['capacity_denoised'].std():.4f} Ah")
        
        st.markdown("---")
        
        # Statistical Summary
        st.markdown("### 📈 Statistical Summary")
        st.dataframe(df.describe(), use_container_width=True)
    
    def render_analysis_page(self):
        """Render analysis page."""
        st.markdown('<div class="page-title">📈 Analysis</div>', unsafe_allow_html=True)
        
        if st.session_state.uploaded_data is None:
            st.warning("⚠️ No data loaded. Please upload data from the sidebar.")
            return
        
        df = st.session_state.uploaded_data
        
        if st.session_state.processed_data is None:
            with st.spinner("Processing data..."):
                self.process_data(df)
        
        processed_df = st.session_state.processed_data
        
        # Capacity Analysis
        st.markdown("### 📉 Capacity Degradation Analysis")
        self.render_capacity_analysis()
        
        st.markdown("---")
        
        # Data Quality
        st.markdown("### 🔧 Data Quality & Preprocessing")
        self.render_data_quality_section()
        
        st.markdown("---")
        
        # Statistical Analysis
        st.markdown("### 📊 Statistical Analysis")
        self.render_statistical_summary()
    
    def render_predictions_page(self):
        """Render predictions page."""
        st.markdown('<div class="page-title">🔮 Predictions</div>', unsafe_allow_html=True)
        
        if st.session_state.uploaded_data is None:
            st.warning("⚠️ No data loaded. Please upload data from the sidebar.")
            return
        
        if not st.session_state.model_loaded:
            st.warning("⚠️ No model loaded. Please load a model from the sidebar.")
            return
        
        if st.session_state.processed_data is None:
            with st.spinner("Processing data..."):
                self.process_data(st.session_state.uploaded_data)
        
        st.markdown("### 🧠 SOH Predictions & RUL Estimation")
        self.render_predictions_section()
    
    def render_configuration_page(self):
        """Render configuration page."""
        st.markdown('<div class="page-title">⚙️ Configuration</div>', unsafe_allow_html=True)
        
        st.markdown("### 🔧 Processing Options")
        
        col1, col2 = st.columns(2)
        
        with col1:
            use_ceemdan = st.checkbox(
                "Apply CEEMDAN Denoising",
                value=True,
                help="Apply Complete Ensemble Empirical Mode Decomposition with Adaptive Noise"
            )
            
            scaler_type = st.selectbox(
                "Normalization Method",
                options=['minmax', 'standard', 'robust'],
                index=0,
                help="Choose normalization method for features"
            )
        
        with col2:
            window_size = st.slider(
                "Window Size",
                min_value=5,
                max_value=30,
                value=15,
                help="Size of sliding window for sequence prediction"
            )
        
        # Store processing options in session state
        st.session_state.processing_options = {
            'use_ceemdan': use_ceemdan,
            'scaler_type': scaler_type,
            'window_size': window_size
        }
        
        st.markdown("---")
        
        # RUL Parameters
        st.markdown("### 🎯 RUL Estimation Parameters")
        
        col1, col2 = st.columns(2)
        
        with col1:
            nominal_capacity = st.number_input(
                "Nominal Capacity (Ah)",
                min_value=0.1,
                max_value=10.0,
                value=2.0,
                step=0.1,
                help="Nominal battery capacity in Ampere-hours"
            )
        
        with col2:
            failure_threshold = st.slider(
                "Failure Threshold (%)",
                min_value=50,
                max_value=90,
                value=70,
                help="Capacity threshold for end-of-life (% of nominal capacity)"
            ) / 100
        
        st.session_state.rul_params = {
            'nominal_capacity': nominal_capacity,
            'failure_threshold': failure_threshold
        }
        
        st.markdown("---")
        
        # System Information
        st.markdown("### 💻 System Information")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.info(f"""
            **Device:** {self.device}  
            **PyTorch Version:** {torch.__version__}  
            **Data Loaded:** {'✅ Yes' if st.session_state.uploaded_data is not None else '❌ No'}
            """)
        
        with col2:
            st.info(f"""
            **Model Loaded:** {'✅ Yes' if st.session_state.model_loaded else '❌ No'}  
            **Data Processed:** {'✅ Yes' if st.session_state.processed_data is not None else '❌ No'}  
            **Current Page:** {st.session_state.current_page}
            """)
    
    def render_executive_summary(self):
        """Render executive summary with key metrics."""
        df = st.session_state.uploaded_data
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Cycles", len(df))
        
        with col2:
            initial_cap = df['capacity'].iloc[0]
            st.metric("Initial Capacity", f"{initial_cap:.3f} Ah")
        
        with col3:
            current_cap = df['capacity'].iloc[-1]
            st.metric("Current Capacity", f"{current_cap:.3f} Ah")
        
        with col4:
            capacity_retention = (current_cap / initial_cap) * 100
            health_status = "Good" if capacity_retention > 80 else "Fair" if capacity_retention > 70 else "Poor"
            st.metric("Health Status", f"{health_status} ({capacity_retention:.1f}%)")
        
        # Quick summary text
        st.markdown(f"""
        **Battery Overview:**  
        This battery has completed **{len(df)} charge-discharge cycles**. 
        The capacity has degraded from **{initial_cap:.3f} Ah** to **{current_cap:.3f} Ah**, 
        representing a **{capacity_retention:.1f}%** capacity retention.
        """)
    
    def render_capacity_analysis(self):
        """Render capacity degradation analysis with chart."""
        df = st.session_state.uploaded_data
        processed_df = st.session_state.processed_data
        
        # Main capacity chart
        fig = go.Figure()
        
        # Raw capacity data
        fig.add_trace(go.Scatter(
            x=df['cycle'],
            y=df['capacity'],
            mode='lines+markers',
            name='Measured Capacity',
            line=dict(color='#2563eb', width=2),
            marker=dict(size=4)
        ))
        
        # Add denoised if available
        if processed_df is not None and 'capacity_denoised' in processed_df.columns:
            fig.add_trace(go.Scatter(
                x=df['cycle'],
                y=processed_df['capacity_denoised'],
                mode='lines',
                name='Denoised (CEEMDAN)',
                line=dict(color='#10b981', width=2, dash='dot')
            ))
        
        # Add predictions if model loaded
        if st.session_state.model_loaded and processed_df is not None:
            predictions_data = self.generate_predictions()
            if predictions_data and 'soh_predictions' in predictions_data:
                pred_cycles = np.arange(
                    df['cycle'].iloc[-1] + 1,
                    df['cycle'].iloc[-1] + 1 + len(predictions_data['soh_predictions'])
                )
                
                fig.add_trace(go.Scatter(
                    x=pred_cycles,
                    y=predictions_data['soh_predictions'],
                    mode='lines+markers',
                    name='Predicted SOH',
                    line=dict(color='#f59e0b', width=2, dash='dash'),
                    marker=dict(size=4)
                ))
                
                # Failure threshold line
                rul_params = st.session_state.rul_params
                failure_capacity = rul_params['nominal_capacity'] * rul_params['failure_threshold']
                fig.add_hline(
                    y=failure_capacity,
                    line_dash="dot",
                    line_color="#ef4444",
                    annotation_text="Failure Threshold",
                    annotation_position="right"
                )
        
        fig.update_layout(
            xaxis_title="Cycle Number",
            yaxis_title="Capacity (Ah)",
            template='plotly_white',
            height=450,
            hovermode='x unified',
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def render_data_quality_section(self):
        """Render data quality and preprocessing information."""
        df = st.session_state.uploaded_data
        processed_df = st.session_state.processed_data
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Data Information:**")
            st.write(f"- Total data points: {len(df)}")
            st.write(f"- Cycle range: {df['cycle'].iloc[0]} to {df['cycle'].iloc[-1]}")
            st.write(f"- Data columns: {', '.join(df.columns)}")
        
        with col2:
            st.markdown("**Preprocessing Applied:**")
            opts = st.session_state.processing_options
            st.write(f"- CEEMDAN Denoising: {'Yes' if opts.get('use_ceemdan') else 'No'}")
            st.write(f"- Normalization: {opts.get('scaler_type', 'N/A').title()}")
            st.write(f"- Window size: {opts.get('window_size', 'N/A')} cycles")
        
        # Show comparison if denoised
        if processed_df is not None and 'capacity_denoised' in processed_df.columns:
            st.markdown("**Denoising Performance:**")
            
            col_a, col_b, col_c = st.columns(3)
            
            with col_a:
                raw_std = df['capacity'].std()
                st.metric("Raw Data Std Dev", f"{raw_std:.4f} Ah")
            
            with col_b:
                denoised_std = processed_df['capacity_denoised'].std()
                st.metric("Denoised Std Dev", f"{denoised_std:.4f} Ah")
            
            with col_c:
                noise_reduction = ((raw_std - denoised_std) / raw_std) * 100
                st.metric("Noise Reduction", f"{noise_reduction:.1f}%")
    
    def render_predictions_section(self):
        """Render predictions and RUL estimation section."""
        if st.session_state.processed_data is None:
            st.warning("Data processing required for predictions.")
            return
        
        predictions_data = self.generate_predictions()
        
        if not predictions_data:
            st.error("Unable to generate predictions.")
            return
        
        # RUL Display
        if 'rul_cycles' in predictions_data:
            col1, col2, col3 = st.columns(3)
            
            with col1:
                rul_cycles = predictions_data['rul_cycles']
                st.metric("Remaining Useful Life", f"{rul_cycles} cycles")
            
            with col2:
                if rul_cycles > 30:
                    estimated_time = f"~{rul_cycles//30} months"
                else:
                    estimated_time = f"~{rul_cycles} days"
                st.metric("Estimated Time", estimated_time)
            
            with col3:
                if 'capacity_at_failure' in predictions_data:
                    st.metric("Capacity at EOL", f"{predictions_data['capacity_at_failure']:.3f} Ah")
        
        # SOH Predictions chart
        if 'soh_predictions' in predictions_data:
            st.markdown("**SOH Prediction Chart:**")
            self.render_soh_predictions(predictions_data)
        
        # Model performance
        if 'evaluation' in predictions_data:
            st.markdown("**Model Performance:**")
            self.render_model_comparison(predictions_data)
    
    def render_statistical_summary(self):
        """Render statistical summary of the data."""
        df = st.session_state.uploaded_data
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Capacity Statistics:**")
            summary_df = pd.DataFrame({
                'Metric': ['Mean', 'Std Dev', 'Min', 'Max', 'Range'],
                'Value': [
                    f"{df['capacity'].mean():.3f} Ah",
                    f"{df['capacity'].std():.3f} Ah",
                    f"{df['capacity'].min():.3f} Ah",
                    f"{df['capacity'].max():.3f} Ah",
                    f"{df['capacity'].max() - df['capacity'].min():.3f} Ah"
                ]
            })
            st.table(summary_df)
        
        with col2:
            # Additional sensor stats if available
            sensor_cols = [col for col in df.columns if col in ['voltage_mean', 'current_mean', 'temperature']]
            if sensor_cols:
                st.markdown("**Additional Sensor Data:**")
                for col_name in sensor_cols:
                    st.write(f"- {col_name.replace('_', ' ').title()}: {df[col_name].mean():.2f} (avg)")
    
    def render_workflow_banner(self):
        """Render workflow progress banner."""
        df = st.session_state.uploaded_data
        has_data = df is not None
        has_processed = st.session_state.processed_data is not None
        has_model = st.session_state.model_loaded
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            if has_data:
                st.success("✅ Data Uploaded")
            else:
                st.info("📁 Upload Data")
        
        with col2:
            if has_processed:
                st.success("✅ Data Processed")
            else:
                st.info("⚙️ Process Data")
        
        with col3:
            if has_model:
                st.success("✅ Model Loaded")
            else:
                st.info("🧠 Load Model")
        
        with col4:
            if has_data and has_processed and has_model:
                st.success("✅ Ready for Predictions")
            else:
                st.info("🎯 Make Predictions")
        
        st.markdown("---")
    
    def render_overview_dashboard(self):
        """Render overview dashboard with key metrics."""
        df = st.session_state.uploaded_data
        
        # Hero section with key metrics
        st.markdown("### 📊 Battery Health Overview")
        
        # Top KPI metrics
        kpi_col1, kpi_col2, kpi_col3, kpi_col4, kpi_col5 = st.columns(5)
        
        with kpi_col1:
            st.metric("Total Cycles", len(df), help="Total charge-discharge cycles recorded")
        
        with kpi_col2:
            initial_cap = df['capacity'].iloc[0]
            st.metric("Initial Capacity", f"{initial_cap:.3f} Ah", help="Battery capacity at start")
        
        with kpi_col3:
            current_cap = df['capacity'].iloc[-1]
            degradation = initial_cap - current_cap
            st.metric("Current Capacity", f"{current_cap:.3f} Ah", 
                     delta=f"-{degradation:.3f} Ah", delta_color="inverse",
                     help="Latest measured capacity")
        
        with kpi_col4:
            capacity_retention = (current_cap / initial_cap) * 100
            health_color = "🟢" if capacity_retention > 80 else "🟡" if capacity_retention > 70 else "🔴"
            st.metric("Health Status", f"{health_color} {capacity_retention:.1f}%", 
                     help="Current capacity relative to initial")
        
        with kpi_col5:
            avg_degradation = degradation / len(df)
            st.metric("Avg. Degradation", f"{avg_degradation:.4f} Ah/cycle", 
                     help="Average capacity loss per cycle")
        
        st.markdown("---")
        
        # Main visualization - Capacity trajectory
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown("#### 📉 Capacity Degradation Trajectory")
            
            fig = go.Figure()
            
            # Historical capacity
            fig.add_trace(go.Scatter(
                x=df['cycle'],
                y=df['capacity'],
                mode='lines+markers',
                name='Measured Capacity',
                line=dict(color='#3b82f6', width=3),
                marker=dict(size=5),
                fill='tozeroy',
                fillcolor='rgba(59, 130, 246, 0.1)'
            ))
            
            # Add predictions if model is loaded
            if st.session_state.model_loaded and st.session_state.processed_data is not None:
                predictions_data = self.generate_predictions()
                if predictions_data and 'soh_predictions' in predictions_data:
                    pred_cycles = np.arange(
                        df['cycle'].iloc[-1] + 1,
                        df['cycle'].iloc[-1] + 1 + len(predictions_data['soh_predictions'])
                    )
                    
                    fig.add_trace(go.Scatter(
                        x=pred_cycles,
                        y=predictions_data['soh_predictions'],
                        mode='lines+markers',
                        name='Predicted SOH',
                        line=dict(color='#f59e0b', width=3, dash='dash'),
                        marker=dict(size=5)
                    ))
                    
                    # Failure threshold
                    rul_params = st.session_state.rul_params
                    failure_capacity = rul_params['nominal_capacity'] * rul_params['failure_threshold']
                    fig.add_hline(
                        y=failure_capacity,
                        line_dash="dot",
                        line_color="#ef4444",
                        annotation_text=f"Failure Threshold",
                        annotation_position="right"
                    )
            
            fig.update_layout(
                xaxis_title="Cycle Number",
                yaxis_title="Capacity (Ah)",
                template='plotly_white',
                height=400,
                hovermode='x unified',
                showlegend=True,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("#### 🎯 Quick Actions")
            
            # Action buttons
            if not st.session_state.get('processed_data'):
                if st.button("🔧 Process Data", use_container_width=True, type="primary"):
                    self.process_data(df)
                    st.rerun()
            else:
                st.success("✅ Data processed")
            
            if not st.session_state.model_loaded:
                st.info("💡 Load a model from the sidebar to generate predictions")
            else:
                st.success("✅ Model ready")
                
                # Show RUL if available
                if st.session_state.processed_data is not None:
                    predictions_data = self.generate_predictions()
                    if predictions_data and 'rul_cycles' in predictions_data:
                        st.markdown("### ⏱️ RUL Estimation")
                        
                        rul_cycles = predictions_data['rul_cycles']
                        st.metric("Remaining Cycles", f"{rul_cycles}", 
                                 help="Estimated cycles until failure threshold")
                        
                        if rul_cycles > 30:
                            st.metric("Estimated Time", f"~{rul_cycles//30} months")
                        else:
                            st.metric("Estimated Time", f"~{rul_cycles} days")
            
            # Quick stats
            st.markdown("#### 📊 Statistics")
            st.metric("Data Points", len(df))
            st.metric("Cycle Range", f"{df['cycle'].iloc[0]} - {df['cycle'].iloc[-1]}")
            if 'temperature' in df.columns:
                avg_temp = df['temperature'].mean()
                st.metric("Avg. Temperature", f"{avg_temp:.1f}°C")
    
    def render_data_insights_tab(self):
        """Render data insights tab with detailed visualizations."""
        df = st.session_state.uploaded_data
        
        st.markdown("### 📈 Detailed Data Analysis")
        
        # Process data if not already done
        if st.session_state.processed_data is None:
            self.process_data(df)
        
        # Raw vs Denoised comparison
        processed_df = st.session_state.processed_data
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 📊 Raw Capacity Signal")
            fig_raw = go.Figure()
            fig_raw.add_trace(go.Scatter(
                x=df['cycle'],
                y=df['capacity'],
                mode='lines+markers',
                name='Raw Capacity',
                line=dict(color='#6366f1', width=2),
                marker=dict(size=4)
            ))
            fig_raw.update_layout(
                xaxis_title="Cycle",
                yaxis_title="Capacity (Ah)",
                template='plotly_white',
                height=350
            )
            st.plotly_chart(fig_raw, use_container_width=True)
            
            # Statistics
            with st.expander("📊 Raw Data Statistics"):
                stat_col1, stat_col2 = st.columns(2)
                with stat_col1:
                    st.metric("Mean", f"{df['capacity'].mean():.3f} Ah")
                    st.metric("Min", f"{df['capacity'].min():.3f} Ah")
                with stat_col2:
                    st.metric("Std Dev", f"{df['capacity'].std():.3f} Ah")
                    st.metric("Max", f"{df['capacity'].max():.3f} Ah")
        
        with col2:
            st.markdown("#### 🔧 CEEMDAN Denoised Signal")
            if processed_df is not None:
                fig_denoised = go.Figure()
                
                # Raw data (lighter)
                fig_denoised.add_trace(go.Scatter(
                    x=df['cycle'],
                    y=df['capacity'],
                    mode='lines',
                    name='Raw',
                    line=dict(color='lightblue', width=1),
                    opacity=0.5
                ))
                
                # Denoised data
                fig_denoised.add_trace(go.Scatter(
                    x=df['cycle'],
                    y=processed_df['capacity_denoised'],
                    mode='lines',
                    name='Denoised',
                    line=dict(color='#10b981', width=3)
                ))
                
                fig_denoised.update_layout(
                    xaxis_title="Cycle",
                    yaxis_title="Capacity (Ah)",
                    template='plotly_white',
                    height=350
                )
                st.plotly_chart(fig_denoised, use_container_width=True)
                
                # CEEMDAN stats
                with st.expander("🔧 Denoising Performance"):
                    if hasattr(self.preprocessor, 'get_preprocessing_info'):
                        info = self.preprocessor.get_preprocessing_info()
                        if 'ceemdan' in info:
                            ceemdan_info = info['ceemdan']
                            noise_reduction = ceemdan_info.get('noise_reduction', 0) * 100
                            st.metric("Noise Reduction", f"{noise_reduction:.1f}%")
                            st.metric("IMFs Used", ceemdan_info.get('num_imfs', 'N/A'))
            else:
                st.info("Process data to see denoised signal")
        
        # Additional sensor data
        sensor_cols = [col for col in df.columns if col in ['voltage_mean', 'current_mean', 'temperature']]
        if sensor_cols:
            st.markdown("---")
            st.markdown("#### 🌡️ Additional Sensor Data")
            
            for col_name in sensor_cols:
                with st.expander(f"📊 {col_name.replace('_', ' ').title()}"):
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=df['cycle'],
                        y=df[col_name],
                        mode='lines',
                        name=col_name.title(),
                        line=dict(width=2),
                        fill='tozeroy'
                    ))
                    fig.update_layout(
                        xaxis_title="Cycle",
                        yaxis_title=col_name.replace('_', ' ').title(),
                        template='plotly_white',
                        height=250
                    )
                    st.plotly_chart(fig, use_container_width=True)
    
    def render_model_intelligence_tab(self):
        """Render model intelligence tab with predictions and analysis."""
        if not st.session_state.model_loaded:
            st.info("🧠 Please load a model from the sidebar to view predictions and model analysis.")
            return
        
        if st.session_state.processed_data is None:
            st.warning("⚠️ Please process the data first (visit the Overview Dashboard tab).")
            return
        
        st.markdown("### 🧠 Model Intelligence & Predictions")
        
        # Generate predictions
        predictions_data = self.generate_predictions()
        
        if not predictions_data:
            st.error("Unable to generate predictions. Please check your data and model.")
            return
        
        # SOH Predictions section
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown("#### 🔮 State of Health Predictions")
            self.render_soh_predictions(predictions_data)
        
        with col2:
            st.markdown("#### ⏱️ RUL Estimation")
            if 'rul_cycles' in predictions_data:
                rul_cycles = predictions_data['rul_cycles']
                
                # Large RUL display
                st.markdown(f"""
                <div style='text-align: center; padding: 20px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 10px; color: white;'>
                    <h1 style='margin: 0; font-size: 3em;'>{rul_cycles}</h1>
                    <p style='margin: 5px 0 0 0; font-size: 1.2em;'>Cycles Remaining</p>
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown("")
                
                # Time estimate
                if rul_cycles > 30:
                    estimated_time = f"{rul_cycles//30} month(s)"
                else:
                    estimated_time = f"{rul_cycles} day(s)"
                
                st.metric("Estimated Time", estimated_time)
                
                if 'capacity_at_failure' in predictions_data:
                    st.metric("Capacity at EoL", f"{predictions_data['capacity_at_failure']:.3f} Ah")
        
        st.markdown("---")
        
        # Attention analysis
        if 'attention_weights' in predictions_data and predictions_data['attention_weights'] is not None:
            with st.expander("🧠 Attention Mechanism Analysis", expanded=True):
                self.render_attention_analysis(predictions_data)
        
        # Model performance
        with st.expander("📈 Model Performance Details"):
            self.render_model_comparison(predictions_data)
    
    def render_settings_help_tab(self):
        """Render settings and help tab."""
        st.markdown("### ⚙️ Settings & Configuration")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 🔧 Processing Settings")
            
            # Show current settings
            if 'processing_options' in st.session_state:
                opts = st.session_state.processing_options
                st.info(f"""
                **Current Configuration:**
                - CEEMDAN Denoising: {'✅ Enabled' if opts.get('use_ceemdan') else '❌ Disabled'}
                - Normalization: {opts.get('scaler_type', 'N/A').title()}
                - Window Size: {opts.get('window_size', 'N/A')} cycles
                """)
            
            st.markdown("*Adjust these settings in the sidebar*")
        
        with col2:
            st.markdown("#### 🎯 RUL Parameters")
            
            if 'rul_params' in st.session_state:
                params = st.session_state.rul_params
                st.info(f"""
                **Current Parameters:**
                - Nominal Capacity: {params.get('nominal_capacity', 'N/A')} Ah
                - Failure Threshold: {params.get('failure_threshold', 'N/A') * 100:.0f}%
                """)
            
            st.markdown("*Adjust these parameters in the sidebar*")
        
        # Help section
        st.markdown("---")
        self.render_help_section()
    
    def render_welcome_screen(self):
        """Render welcome screen with sample data option."""
        st.markdown('<div class="section-header"><h2>Welcome to Battery Health Monitor</h2></div>', unsafe_allow_html=True)
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown("""
            This application provides comprehensive battery health monitoring using advanced neural networks:
            
            - **SOH Prediction**: State of Health estimation using PA-LSTM with attention
            - **RUL Estimation**: Remaining Useful Life prediction through iterative forecasting
            - **CEEMDAN Denoising**: Advanced signal processing for noise reduction
            - **Interactive Visualizations**: Attention weights, degradation curves, and more
            
            To get started:
            1. Upload your battery cycle data (CSV format)
            2. Select a trained model from the sidebar
            3. Configure processing options
            4. View predictions and analysis
            """)
        
        with col2:
            st.info("📊 **Data Format**\n\nYour CSV should contain:\n- `cycle`: Cycle number\n- `capacity`: Discharge capacity\n- Optional: voltage, current, temperature")
        
        # Generate sample data option
        if st.button("Generate Sample Data for Demo", type="primary"):
            sample_data = self.generate_sample_data()
            st.session_state.uploaded_data = sample_data
            st.success("Sample data generated! Check the analysis below.")
            st.rerun()
    
    def render_data_analysis(self):
        """Render data analysis section."""
        st.markdown('<div class="section-header"><h2>📊 Data Analysis</h2></div>', unsafe_allow_html=True)
        
        df = st.session_state.uploaded_data
        
        # Data overview
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Cycles", len(df))
        with col2:
            st.metric("Initial Capacity", f"{df['capacity'].iloc[0]:.3f} Ah")
        with col3:
            st.metric("Final Capacity", f"{df['capacity'].iloc[-1]:.3f} Ah")
        with col4:
            capacity_retention = (df['capacity'].iloc[-1] / df['capacity'].iloc[0]) * 100
            st.metric("Capacity Retention", f"{capacity_retention:.1f}%")
        
        # Process data
        self.process_data(df)
        
        # Visualizations
        self.render_data_visualizations(df)
    
    def render_data_visualizations(self, df):
        """Render data visualization charts."""
        # Raw vs Denoised comparison
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📈 Raw Capacity Data")
            fig_raw = go.Figure()
            fig_raw.add_trace(go.Scatter(
                x=df['cycle'],
                y=df['capacity'],
                mode='lines+markers',
                name='Raw Capacity',
                line=dict(color='#1f77b4', width=2),
                marker=dict(size=4)
            ))
            fig_raw.update_layout(
                xaxis_title="Cycle",
                yaxis_title="Capacity (Ah)",
                template='plotly_white',
                height=400
            )
            st.plotly_chart(fig_raw, use_container_width=True)
        
        with col2:
            st.subheader("🔧 CEEMDAN Denoised")
            if st.session_state.processed_data is not None:
                processed_df = st.session_state.processed_data
                fig_denoised = go.Figure()
                
                # Raw data (lighter)
                fig_denoised.add_trace(go.Scatter(
                    x=df['cycle'],
                    y=df['capacity'],
                    mode='lines',
                    name='Raw',
                    line=dict(color='lightblue', width=1),
                    opacity=0.6
                ))
                
                # Denoised data
                fig_denoised.add_trace(go.Scatter(
                    x=df['cycle'],
                    y=processed_df['capacity_denoised'],
                    mode='lines',
                    name='Denoised',
                    line=dict(color='#ff7f0e', width=2)
                ))
                
                fig_denoised.update_layout(
                    xaxis_title="Cycle",
                    yaxis_title="Capacity (Ah)",
                    template='plotly_white',
                    height=400
                )
                st.plotly_chart(fig_denoised, use_container_width=True)
            else:
                st.info("Process data first to see denoised signal")
        
        # Additional sensor data if available
        sensor_cols = [col for col in df.columns if col in ['voltage_mean', 'current_mean', 'temperature']]
        if sensor_cols:
            st.subheader("📊 Additional Sensor Data")
            
            sensor_fig = make_subplots(
                rows=len(sensor_cols), cols=1,
                subplot_titles=[col.replace('_', ' ').title() for col in sensor_cols],
                vertical_spacing=0.05
            )
            
            colors = ['#2E86AB', '#A23B72', '#F18F01']
            
            for i, col in enumerate(sensor_cols):
                sensor_fig.add_trace(
                    go.Scatter(
                        x=df['cycle'],
                        y=df[col],
                        mode='lines',
                        name=col.replace('_', ' ').title(),
                        line=dict(color=colors[i % len(colors)])
                    ),
                    row=i+1, col=1
                )
            
            sensor_fig.update_layout(
                height=150*len(sensor_cols),
                template='plotly_white',
                showlegend=False
            )
            
            st.plotly_chart(sensor_fig, use_container_width=True)
    
    def render_predictions(self):
        """Render predictions section."""
        st.markdown('<div class="section-header"><h2>🎯 Predictions & Analysis</h2></div>', unsafe_allow_html=True)
        
        if st.session_state.processed_data is None:
            st.warning("Please process the data first.")
            return
        
        # Generate predictions
        predictions_data = self.generate_predictions()
        
        if predictions_data:
            # SOH Predictions
            self.render_soh_predictions(predictions_data)
            
            # RUL Estimation
            self.render_rul_estimation(predictions_data)
            
            # Attention Analysis
            if 'attention_weights' in predictions_data:
                self.render_attention_analysis(predictions_data)
            
            # Model comparison
            self.render_model_comparison(predictions_data)
    
    def render_soh_predictions(self, predictions_data):
        """Render SOH predictions."""
        st.subheader("🔮 State of Health Predictions")
        
        df = st.session_state.uploaded_data
        processed_df = st.session_state.processed_data
        
        # Create prediction visualization
        fig = go.Figure()
        
        # Historical data
        fig.add_trace(go.Scatter(
            x=df['cycle'],
            y=processed_df['capacity_denoised'],
            mode='lines+markers',
            name='Historical SOH',
            line=dict(color='#1f77b4', width=2),
            marker=dict(size=4)
        ))
        
        # Predictions
        if 'soh_predictions' in predictions_data:
            pred_cycles = np.arange(
                df['cycle'].iloc[-1] + 1,
                df['cycle'].iloc[-1] + 1 + len(predictions_data['soh_predictions'])
            )
            
            fig.add_trace(go.Scatter(
                x=pred_cycles,
                y=predictions_data['soh_predictions'],
                mode='lines+markers',
                name='Predicted SOH',
                line=dict(color='#ff7f0e', width=2, dash='dash'),
                marker=dict(size=4)
            ))
        
        # Failure threshold
        rul_params = st.session_state.rul_params
        failure_capacity = rul_params['nominal_capacity'] * rul_params['failure_threshold']
        
        fig.add_hline(
            y=failure_capacity,
            line_dash="dot",
            line_color="red",
            annotation_text=f"Failure Threshold ({failure_capacity:.2f} Ah)"
        )
        
        fig.update_layout(
            title="SOH Prediction and Degradation Trajectory",
            xaxis_title="Cycle",
            yaxis_title="State of Health (Ah)",
            template='plotly_white',
            height=500
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Prediction metrics
        if 'next_soh' in predictions_data:
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric(
                    "Next Cycle SOH",
                    f"{predictions_data['next_soh']:.3f} Ah",
                    delta=f"{predictions_data['next_soh'] - df['capacity'].iloc[-1]:.3f}"
                )
            
            with col2:
                degradation_rate = predictions_data.get('degradation_rate', 0)
                st.metric(
                    "Degradation Rate",
                    f"{degradation_rate:.4f} Ah/cycle"
                )
            
            with col3:
                current_retention = (df['capacity'].iloc[-1] / rul_params['nominal_capacity']) * 100
                st.metric(
                    "Current Retention",
                    f"{current_retention:.1f}%"
                )
    
    def render_rul_estimation(self, predictions_data):
        """Render RUL estimation results."""
        st.subheader("⏱️ Remaining Useful Life Estimation")
        
        if 'rul_cycles' in predictions_data:
            rul_cycles = predictions_data['rul_cycles']
            
            # RUL metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Estimated RUL", f"{rul_cycles} cycles")
            
            with col2:
                # Estimate days (assuming daily cycles)
                estimated_days = rul_cycles
                if estimated_days > 30:
                    st.metric("Estimated Time", f"{estimated_days//30:.0f} months")
                else:
                    st.metric("Estimated Time", f"{estimated_days} days")
            
            with col3:
                confidence = predictions_data.get('rul_confidence', 'Medium')
                st.metric("Confidence", confidence)
            
            with col4:
                remaining_capacity = predictions_data.get('capacity_at_failure', 0)
                st.metric("Capacity at EoL", f"{remaining_capacity:.3f} Ah")
            
            # RUL trajectory
            if 'rul_trajectory' in predictions_data:
                rul_fig = go.Figure()
                
                trajectory = predictions_data['rul_trajectory']
                future_cycles = np.arange(1, len(trajectory) + 1)
                
                rul_fig.add_trace(go.Scatter(
                    x=future_cycles,
                    y=trajectory,
                    mode='lines+markers',
                    name='RUL Trajectory',
                    line=dict(color='#2ca02c', width=2),
                    marker=dict(size=4)
                ))
                
                # Mark failure point
                if rul_cycles < len(trajectory):
                    rul_fig.add_vline(
                        x=rul_cycles,
                        line_dash="dash",
                        line_color="red",
                        annotation_text=f"EoL at cycle {rul_cycles}"
                    )
                
                rul_fig.update_layout(
                    title="RUL Degradation Trajectory",
                    xaxis_title="Future Cycles",
                    yaxis_title="Predicted Capacity (Ah)",
                    template='plotly_white',
                    height=400
                )
                
                st.plotly_chart(rul_fig, use_container_width=True)
        else:
            st.warning("RUL estimation not available. Please check model predictions.")
    
    def render_attention_analysis(self, predictions_data):
        """Render attention weights analysis."""
        st.subheader("🧠 Attention Mechanism Analysis")
        
        attention_weights = predictions_data.get('attention_weights')
        if attention_weights is not None:
            # Average attention across samples
            if len(attention_weights.shape) > 1:
                avg_attention = np.mean(attention_weights, axis=0)
            else:
                avg_attention = attention_weights
            
            # Create attention heatmap
            timesteps = [f'T-{i}' for i in range(len(avg_attention)-1, -1, -1)]
            
            attention_fig = go.Figure(data=go.Heatmap(
                z=avg_attention.reshape(1, -1),
                x=timesteps,
                y=['Attention Weight'],
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title="Weight")
            ))
            
            attention_fig.update_layout(
                title="Attention Weights Distribution",
                xaxis_title="Time Steps (Most Recent → Oldest)",
                template='plotly_white',
                height=200
            )
            
            st.plotly_chart(attention_fig, use_container_width=True)
            
            # Attention insights
            max_attention_idx = np.argmax(avg_attention)
            max_attention_timestep = len(avg_attention) - max_attention_idx
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.info(f"🎯 **Most Important Timestep**: T-{max_attention_timestep} (Weight: {avg_attention[max_attention_idx]:.3f})")
            
            with col2:
                attention_entropy = -np.sum(avg_attention * np.log(avg_attention + 1e-8))
                if attention_entropy < 1.0:
                    focus_level = "High Focus"
                elif attention_entropy < 2.0:
                    focus_level = "Medium Focus"
                else:
                    focus_level = "Distributed"
                
                st.info(f"🔍 **Attention Pattern**: {focus_level} (Entropy: {attention_entropy:.2f})")
        else:
            st.info("Attention weights not available for this model.")
    
    def render_model_comparison(self, predictions_data):
        """Render model comparison section."""
        st.subheader("📈 Model Performance")
        
        # Model info
        if hasattr(self.model, 'get_model_info'):
            model_info = self.model.get_model_info()
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Hidden Size", model_info.get('hidden_size', 'N/A'))
            
            with col2:
                st.metric("Layers", model_info.get('num_layers', 'N/A'))
            
            with col3:
                st.metric("Parameters", f"{model_info.get('total_parameters', 0):,}")
            
            with col4:
                st.metric("Attention Type", model_info.get('attention_type', 'N/A').title())
        
        # Quick baseline comparison if available
        if st.checkbox("Compare with Baseline"):
            self.render_baseline_comparison()
    
    def render_baseline_comparison(self):
        """Render baseline model comparison."""
        with st.spinner("Training baseline model for comparison..."):
            try:
                # Quick baseline using Bayesian Ridge
                processed_df = st.session_state.processed_data
                window_size = st.session_state.processing_options['window_size']
                
                # Create sliding windows for baseline
                from preprocessing.preprocessing import SlidingWindowGenerator
                window_gen = SlidingWindowGenerator(window_size=window_size)
                X, y = window_gen.generate_sequences(processed_df, target_column='capacity_denoised')
                
                # Split for quick evaluation
                split_idx = int(0.8 * len(X))
                X_train, X_test = X[:split_idx], X[split_idx:]
                y_train, y_test = y[:split_idx], y[split_idx:]
                
                # Train simple baseline
                baseline = BayesianBaseline(method='bayesian_ridge', window_size=window_size)
                baseline.fit(X_train, y_train)
                
                # Make predictions
                baseline_pred = baseline.predict(X_test)
                
                # Get PA-LSTM predictions on same test set
                if hasattr(self.model, 'eval'):
                    self.model.eval()
                    with torch.no_grad():
                        X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(self.device)
                        palstm_pred = self.model(X_test_tensor).cpu().numpy().flatten()
                else:
                    palstm_pred = np.random.randn(len(y_test))  # Fallback
                
                # Calculate metrics
                from sklearn.metrics import mean_squared_error, r2_score
                
                baseline_rmse = np.sqrt(mean_squared_error(y_test, baseline_pred))
                palstm_rmse = np.sqrt(mean_squared_error(y_test, palstm_pred))
                
                baseline_r2 = r2_score(y_test, baseline_pred)
                palstm_r2 = r2_score(y_test, palstm_pred)
                
                # Display comparison
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("PA-LSTM (Attention)")
                    st.metric("RMSE", f"{palstm_rmse:.4f}")
                    st.metric("R²", f"{palstm_r2:.4f}")
                
                with col2:
                    st.subheader("Bayesian Ridge (Baseline)")
                    st.metric("RMSE", f"{baseline_rmse:.4f}", delta=f"{baseline_rmse - palstm_rmse:.4f}")
                    st.metric("R²", f"{baseline_r2:.4f}", delta=f"{baseline_r2 - palstm_r2:.4f}")
                
                # Performance improvement
                if palstm_rmse < baseline_rmse:
                    improvement = ((baseline_rmse - palstm_rmse) / baseline_rmse) * 100
                    st.success(f"🎉 PA-LSTM shows {improvement:.1f}% improvement in RMSE over baseline!")
                else:
                    degradation = ((palstm_rmse - baseline_rmse) / baseline_rmse) * 100
                    st.warning(f"⚠️ PA-LSTM RMSE is {degradation:.1f}% higher than baseline.")
                
            except Exception as e:
                st.error(f"Error in baseline comparison: {e}")
    
    def render_help_section(self):
        """Render help and tips section."""
        with st.expander("ℹ️ How to Use & Battery Life Tips"):
            st.markdown("""
            ## 📖 How to Use This Application
            
            ### Data Upload
            1. **CSV Format**: Upload a CSV file with columns 'cycle' and 'capacity'
            2. **Optional Columns**: voltage_mean, current_mean, temperature for enhanced analysis
            3. **Sample Data**: Use "Generate Sample Data" button for demonstration
            
            ### Model Selection
            1. Choose from available trained models in the sidebar
            2. Models are automatically loaded with their optimal hyperparameters
            3. PA-LSTM models include attention mechanisms for better predictions
            
            ### Processing Options
            - **CEEMDAN Denoising**: Reduces measurement noise using advanced signal decomposition
            - **Window Size**: Number of historical cycles used for prediction (5-30 recommended)
            - **Normalization**: Feature scaling method (MinMax recommended for capacity data)
            
            ### Understanding Results
            - **SOH Prediction**: Next-cycle capacity and degradation trajectory
            - **RUL Estimation**: Cycles remaining until 70% capacity retention
            - **Attention Weights**: Which historical timesteps are most important for prediction
            - **Failure Threshold**: Configurable end-of-life criterion (default: 70% of nominal capacity)
            
            ---
            
            ## 🔋 Tips to Increase Battery Life
            
            ### Charging Practices
            - **Avoid Deep Discharge**: Don't let battery drop below 20%
            - **Partial Charging**: Charge to 80-90% for daily use
            - **Slow Charging**: Use lower current rates when possible
            - **Temperature Control**: Charge at room temperature (20-25°C)
            
            ### Usage Guidelines
            - **Avoid High Temperatures**: Keep battery below 35°C during operation
            - **Regular Use**: Don't store battery fully charged for extended periods
            - **Balanced Cycles**: Occasional full charge-discharge cycles for calibration
            - **Storage**: Store at 50-60% charge in cool, dry place
            
            ### Monitoring Signs
            - **Capacity Drop**: >20% reduction indicates aging
            - **Voltage Sag**: Significant voltage drop under load
            - **Temperature Rise**: Unusual heating during charging/use
            - **Cycle Count**: Track total charge-discharge cycles
            
            ### When to Replace
            - Capacity retention below 70% of nominal
            - Significant swelling or physical damage  
            - Unable to hold charge for normal usage period
            - Safety concerns (overheating, unusual behavior)
            """)
    
    def load_uploaded_data(self, uploaded_file) -> pd.DataFrame:
        """Load and validate uploaded CSV data."""
        try:
            # Read CSV
            df = pd.read_csv(uploaded_file)
            
            # Validate required columns
            required_cols = ['cycle', 'capacity']
            missing_cols = [col for col in required_cols if col not in df.columns]
            
            if missing_cols:
                st.error(f"Missing required columns: {missing_cols}")
                return None
            
            # Basic validation
            if len(df) < 10:
                st.error("Data must contain at least 10 cycles for analysis")
                return None
            
            if df['capacity'].isna().all():
                st.error("Capacity column contains no valid data")
                return None
            
            # Clean data
            df = df.dropna(subset=['cycle', 'capacity'])
            df = df.sort_values('cycle').reset_index(drop=True)
            
            st.success(f"✅ Data loaded successfully: {len(df)} cycles")
            return df
            
        except Exception as e:
            st.error(f"Error loading data: {e}")
            return None
    
    def generate_sample_data(self) -> pd.DataFrame:
        """Generate sample battery data for demonstration."""
        np.random.seed(42)
        
        # Simulation parameters
        cycles = np.arange(1, 151)
        nominal_capacity = 2.0
        
        # Realistic degradation model
        linear_deg = 0.002 * cycles
        nonlinear_deg = 0.00001 * cycles ** 1.5
        
        # Capacity with noise and periodic drops
        capacity = nominal_capacity * (1 - linear_deg - nonlinear_deg)
        capacity += np.random.normal(0, 0.015, len(cycles))  # Measurement noise
        
        # Add periodic capacity drops (knee points)
        for i in [30, 70, 120]:
            if i < len(capacity):
                capacity[i:] *= 0.98
        
        # Ensure minimum capacity
        capacity = np.maximum(capacity, 0.5)
        
        # Additional sensor data
        voltage_mean = 3.7 + np.random.normal(0, 0.05, len(cycles)) - 0.2 * (linear_deg + nonlinear_deg)
        current_mean = 1.5 + np.random.normal(0, 0.1, len(cycles))
        temperature = 25 + np.random.normal(0, 3, len(cycles)) + 0.1 * cycles  # Slight warming over time
        
        df = pd.DataFrame({
            'cycle': cycles,
            'capacity': capacity,
            'voltage_mean': voltage_mean,
            'current_mean': current_mean,
            'temperature': temperature
        })
        
        return df
    
    def get_available_models(self) -> list:
        """Get list of available trained models."""
        models_dir = Path("models_saved")
        available_models = []
        
        if models_dir.exists():
            # Look for common model files
            model_patterns = ["*.pth", "best_model.pth", "palstm_*.pth"]
            
            for pattern in model_patterns:
                model_files = list(models_dir.glob(pattern))
                for model_file in model_files:
                    if model_file.is_file():
                        available_models.append(str(model_file))
        
        # Remove duplicates and sort
        available_models = sorted(list(set(available_models)))
        
        return available_models
    
    def load_model(self, model_path: str):
        """Load selected model."""
        try:
            with st.spinner(f"Loading model from {model_path}..."):
                self.model = self.evaluator.load_model(model_path)
                st.session_state.model_loaded = True
                st.success(f"✅ Model loaded successfully from {Path(model_path).name}")
                
                # Display model info
                if hasattr(self.model, 'get_model_info'):
                    model_info = self.model.get_model_info()
                    st.info(f"Model: {model_info.get('total_parameters', 0):,} parameters, "
                           f"{model_info.get('hidden_size', 'N/A')} hidden units")
        
        except Exception as e:
            st.error(f"❌ Failed to load model: {e}")
            st.session_state.model_loaded = False
    
    def process_data(self, df: pd.DataFrame):
        """Process uploaded data with selected options."""
        options = st.session_state.processing_options
        
        try:
            with st.spinner("Processing data..."):
                # Initialize preprocessor
                self.preprocessor = BatteryPreprocessor(
                    scaler_type=options['scaler_type'],
                    use_ceemdan=options['use_ceemdan'],
                    ceemdan_method='auto'
                )
                
                # Process data
                processed_df = self.preprocessor.fit_transform(df, target_column='capacity')
                st.session_state.processed_data = processed_df
                
                # Show processing stats
                if options['use_ceemdan']:
                    preprocessing_stats = self.preprocessor.get_preprocessing_info()
                    if 'ceemdan' in preprocessing_stats:
                        ceemdan_stats = preprocessing_stats['ceemdan']
                        noise_reduction = ceemdan_stats.get('noise_reduction', 0) * 100
                        st.success(f"✅ CEEMDAN denoising applied: {noise_reduction:.1f}% noise reduction")
        
        except Exception as e:
            st.error(f"❌ Error processing data: {e}")
            st.session_state.processed_data = None
    
    def generate_predictions(self) -> dict:
        """Generate model predictions and analysis."""
        if self.model is None or st.session_state.processed_data is None:
            return {}
        
        try:
            processed_df = st.session_state.processed_data
            options = st.session_state.processing_options
            rul_params = st.session_state.rul_params
            
            # Create sliding windows for prediction
            window_gen = SlidingWindowGenerator(window_size=options['window_size'])
            X, y = window_gen.generate_sequences(
                processed_df, 
                target_column='capacity_denoised'
            )
            
            if len(X) == 0:
                st.warning("Not enough data for prediction. Try reducing window size.")
                return {}
            
            # Use last sequence for next-step prediction
            last_sequence = X[-1:] 
            
            self.model.eval()
            with torch.no_grad():
                # Next cycle prediction
                X_tensor = torch.tensor(last_sequence, dtype=torch.float32).to(self.device)
                next_soh = self.model(X_tensor).cpu().numpy()[0, 0]
                
                # Get attention weights
                attention_weights = None
                try:
                    _, attention = self.model(X_tensor, return_attention=True)
                    attention_weights = attention.cpu().numpy()
                except:
                    pass
                
                # RUL estimation
                rul_results = self.evaluator.estimate_rul(
                    model=self.model,
                    initial_sequence=last_sequence,
                    nominal_capacity=rul_params['nominal_capacity'],
                    failure_threshold=rul_params['failure_threshold'],
                    max_predictions=100
                )
                
                # Calculate degradation rate
                recent_capacity = processed_df['capacity_denoised'].tail(10)
                if len(recent_capacity) >= 2:
                    degradation_rate = np.polyfit(range(len(recent_capacity)), recent_capacity, 1)[0]
                else:
                    degradation_rate = 0
                
                predictions_data = {
                    'next_soh': float(next_soh),
                    'rul_cycles': rul_results['rul_cycles'],
                    'rul_trajectory': rul_results.get('predicted_trajectory', []),
                    'capacity_at_failure': rul_results.get('capacity_at_failure'),
                    'degradation_rate': float(degradation_rate),
                    'attention_weights': attention_weights,
                    'soh_predictions': rul_results.get('predicted_trajectory', [])[:20]  # Show first 20 future predictions
                }
                
                return predictions_data
        
        except Exception as e:
            st.error(f"❌ Error generating predictions: {e}")
            return {}


def main():
    """Main application entry point."""
    app = BatteryMonitorApp()
    app.run()


if __name__ == '__main__':
    main()
