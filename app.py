import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Import the ported helper functions
import helper_functions as hf

# --- Page Configuration ---
st.set_page_config(
    page_title="MSNA Burst Detector (Python)",
    layout="wide"
)

# --- Initialize Session State ---
# Streamlit's session_state replaces Shiny's reactiveValues
if 'beat' not in st.session_state:
    st.session_state.beat = None
if 'msna' not in st.session_state:
    st.session_state.msna = None
if 'fs' not in st.session_state:
    st.session_state.fs = None
if 'df_analyzed' not in st.session_state:
    st.session_state.df_analyzed = None
if 'neurogram' not in st.session_state:
    st.session_state.neurogram = None
if 'burst_keep' not in st.session_state:
    st.session_state.burst_keep = None
if 'burst_discard' not in st.session_state:
    st.session_state.burst_discard = None
if 'baroreflex_df' not in st.session_state:
    st.session_state.baroreflex_df = None
if 'burst_incidence' not in st.session_state:
    st.session_state.burst_incidence = None
if 'brs_binned_df' not in st.session_state:
    st.session_state.brs_binned_df = None
if 'brs_incidence_slope' not in st.session_state:
    st.session_state.brs_incidence_slope = None
if 'brs_strength_slope' not in st.session_state:
    st.session_state.brs_strength_slope = None
if 'brs_incidence_r2' not in st.session_state:
    st.session_state.brs_incidence_r2 = None
if 'brs_strength_r2' not in st.session_state:
    st.session_state.brs_strength_r2 = None

# --- Sidebar UI ---
st.sidebar.title("MSNA Burst Detector")

f_beat = st.sidebar.file_uploader("Choose Beat File", type=".csv")
f_msna = st.sidebar.file_uploader("Choose MSNA File", type=".txt")

st.sidebar.markdown("---")

# Use session state to set default min/max times
time_min_default = st.session_state.msna['MSNA_time'].min() if st.session_state.msna is not None else 0.0
time_max_default = st.session_state.msna['MSNA_time'].max() if st.session_state.msna is not None else 100.0

start_time = st.sidebar.number_input("Start (s)", value=time_min_default, min_value=time_min_default, max_value=time_max_default)
end_time = st.sidebar.number_input("End (s)", value=time_max_default, min_value=time_min_default, max_value=time_max_default)

st.sidebar.markdown("---")

if st.session_state.fs:
    st.sidebar.text(f"Sample Frequency = {st.session_state.fs} Hz")
else:
    st.sidebar.text("Sample Frequency = (load data)")

st.sidebar.markdown("---")

# MSNA Select Controls
latency = st.sidebar.number_input("Expected Latency", value=1.3, step=0.1)
t_window = st.sidebar.number_input("Time Window", value=0.3, step=0.05)
snr = st.sidebar.number_input("SNR", value=3.0, step=0.5)
noise_thresh = st.sidebar.number_input("Noise Threshold", value=15.0, step=1.0)
burst_thresh = st.sidebar.number_input("Burst Threshold", value=0.2, step=0.05)
brs_bin_size = st.sidebar.number_input("BRS Bin Size (mmHg)", min_value=1, max_value=5, value=1, step=1)
st.sidebar.markdown("---")

# --- Main Data Loading Logic ---
# This runs when files are uploaded
if f_beat and f_msna and st.session_state.beat is None:
    try:
        beat_df = pd.read_csv(f_beat)
        beat_df = beat_df.rename(columns={'Time': 'time'})
        beat_df['RRI'] = beat_df['time'].diff().shift(-1)
        beat_df['RRI'][beat_df['RRI'] > 2] = np.nan
        beat_df = beat_df.dropna(subset=['RRI'])
        st.session_state.beat = beat_df

        # load MSNA
        msna_df = pd.read_csv(f_msna, sep='\t', skiprows=9, names=["MSNA_time", "BP", "ECG", "MSNA_v"])
        
        # determine and set fs
        fs = round(1 / (msna_df['MSNA_time'][1] - msna_df['MSNA_time'][0]), 1)
        st.session_state.fs = fs
        
        # set bandpass filter
        msna_df = hf.load_MSNA(msna_df, fs)
        st.session_state.msna = msna_df
        
        # Trigger a re-run to update the sidebar number inputs
        st.rerun()
        
    except Exception as e:
        st.sidebar.error(f"Error loading files: {e}")


# --- Analysis Button ---
if st.sidebar.button("Analyze Selection"):
    if st.session_state.beat is not None and st.session_state.msna is not None:
        with st.spinner("Calculation in Progress - be patient!"):
            # 1. Filter data to selected time range
            beat_sel = st.session_state.beat[
                (st.session_state.beat['time'] >= start_time) & 
                (st.session_state.beat['time'] <= end_time)
            ].copy()
            
            msna_sel = st.session_state.msna[
                (st.session_state.msna['MSNA_time'] >= start_time) &
                (st.session_state.msna['MSNA_time'] <= end_time)
            ].copy()

            # 2. Find local maxima
            df = hf.local_maxima(beat_sel, msna_sel, latency, t_window)
            
            # 3. Get unique beats and window data
            df_unique_beats = df.drop_duplicates(subset=['beat_no']).dropna(subset=['RRI'])
            df_windowed = hf.window_msna(df_unique_beats, msna_sel, st.session_state.fs)
            
            # 4. Identify noise spikes
            df_noise = hf.detect_noise(df_windowed, noise_thresh)
            
            # 5. Calculate derivatives (The complex part)
            # This replaces the R nest/map/features logic
            
            # Create a list to store results
            deriv_dfs = []
            beat_groups = df_noise.groupby('beat_no')
            
            for beat_no, group in beat_groups:
                deriv_data = hf.calculate_derivatives(group)
                deriv_data['beat_no'] = beat_no
                deriv_dfs.append(deriv_data)
            
            all_derivs = pd.concat(deriv_dfs, ignore_index=True)
            
            # Merge derivative data back with main df
            # This is complex. We need to associate each derivative df with its beat_no
            # A simpler way: store results in a dictionary
            deriv_dict = {beat_no: hf.calculate_derivatives(group) for beat_no, group in beat_groups}
            burst_df_dict = {beat_no: group for beat_no, group in beat_groups}

            # 6. Find start/end times
            start_end_dict = {}
            for beat_no, deriv_df in deriv_dict.items():
                if not deriv_df.empty:
                    start_end_dict[beat_no] = hf.find_start_end(deriv_df, burst_thresh, snr)

            # 7. Determine burst properties
            characteristics_list = []
            
            # We need to package the data for the get_burst_characteristics function
            # This is the python equivalent of R's nested dataframes
            
            # Get the main characteristics from the unique beats
            analysis_df = df_noise.drop_duplicates(subset='beat_no').copy()
            
            # Add the nested dataframes as objects
            analysis_df['burst_df'] = analysis_df['beat_no'].map(burst_df_dict)
            analysis_df['2ndDerivative'] = analysis_df['beat_no'].map(deriv_dict)
            analysis_df['start_end'] = analysis_df['beat_no'].map(start_end_dict)
                   
            # 1. Drop rows with simple NaNs
            analysis_df = analysis_df.dropna(subset=['MSNA_max', 'start_end'])

            # 2. Drop rows where the nested dataframes are empty (the "ghost beat" problem)
            if not analysis_df.empty:
                analysis_df = analysis_df[analysis_df['burst_df'].apply(lambda df: not df.empty)]
            if not analysis_df.empty:
                analysis_df = analysis_df[analysis_df['2ndDerivative'].apply(lambda df: not df.empty)]
            if not analysis_df.empty:
                analysis_df = analysis_df[analysis_df['start_end'].apply(lambda df: not df.empty)]

            # Apply the characteristics function
            if not analysis_df.empty:
                char_df = analysis_df.apply(hf.get_burst_characteristics, axis=1)
                
                # Join characteristics back to the main analysis_df
                analysis_df = analysis_df.join(char_df)
                # Add the burst_lab logic from the original R code
                analysis_df['amp_thresh'] = (analysis_df['rise_amp'] > burst_thresh) | (analysis_df['fall_amp'] > burst_thresh)
                analysis_df['burst_lab'] = (~analysis_df['noise'] & analysis_df['amp_thresh'])
                # 8. Create final df and store in session state
                analysis_df['selected'] = False # for click-toggling
                st.session_state.df_analyzed = analysis_df
                st.success("Analysis Complete!")
                # --- NEW: Baroreflex Analysis ---
                with st.spinner("Running Baroreflex Analysis..."):
                    # 1. Get SBP/DBP for every beat
                    # We use beat_sel, which is all beats in the range
                    bp_df = hf.calculate_beat_by_beat_bp(beat_sel, msna_sel) 
                    
                    # 2. Get the full MSNA analysis (which we just ran)
                    msna_analysis = st.session_state.df_analyzed 
                    
                    # 3. Merge BP data with MSNA data
                    # Use 'beat_time' as the common key
                    master_df = pd.merge(
                        bp_df, 
                        msna_analysis[['beat_time', 'burst_lab', 'area', 'amp']], 
                        on='beat_time', 
                        how='left'
                    )
                    
                    # 4. Rename for clarity (Step n)
                    master_df = master_df.rename(columns={
                        'DBP': 'DBP_n',
                        'burst_lab': 'MSNA_Presence_n',
                        'area': 'MSNA_Area_n',
                        'amp': 'MSNA_Amp_n'
                    })
                    
                    # 5. Apply the alignment (Step n+1) as requested
                    # This shifts the MSNA data "up" by one row
                    master_df['MSNA_Presence_n_plus_1'] = master_df['MSNA_Presence_n'].shift(-1)
                    master_df['MSNA_Area_n_plus_1'] = master_df['MSNA_Area_n'].shift(-1)
                    master_df['MSNA_Amp_n_plus_1'] = master_df['MSNA_Amp_n'].shift(-1)
                    
                    # 6. Create final, clean df and save to session state
                    # We drop the last row as it won't have an "n+1"
                    baroreflex_df = master_df[
                        ['beat_time', 'DBP_n', 'MSNA_Presence_n_plus_1', 'MSNA_Area_n_plus_1', 'MSNA_Amp_n_plus_1']
                    ].dropna()
                    
                    st.session_state.baroreflex_df = baroreflex_df
                    # --- NEW: Calculate Burst Incidence ---
                    df = st.session_state.df_analyzed
                    
                    # Check for a valid dataframe
                    if not df.empty and 'burst_lab' in df.columns:
                        total_heartbeats = len(df)
                        # .sum() works because True=1 and False=0
                        total_bursts = df['burst_lab'].sum() 
                        
                        if total_heartbeats > 0:
                            incidence = (total_bursts / total_heartbeats) * 100
                            st.session_state.burst_incidence = incidence
                        else:
                            st.session_state.burst_incidence = 0
                    else:
                        st.session_state.burst_incidence = 0
                st.success("Baroreflex Analysis Complete!")
                with st.spinner("Calculating Baroreflex Sensitivity..."):
                    binned_df, inc_slope, str_slope, inc_r2, str_r2 = hf.calculate_brs(
                        st.session_state.baroreflex_df, 
                        brs_bin_size
                    )
                    st.session_state.brs_binned_df = binned_df
                    st.session_state.brs_incidence_slope = inc_slope
                    st.session_state.brs_strength_slope = str_slope
                    st.session_state.brs_incidence_r2 = inc_r2
                    st.session_state.brs_strength_r2 = str_r2
                st.success("BRS Calculation Complete!")
            else:
                st.error("Analysis failed. No valid bursts found or data was insufficient for spline fitting.")


# --- Sidebar UI (Continued) ---
st.sidebar.markdown("---")
if st.sidebar.button("Reset"):
    if st.session_state.df_analyzed is not None:
        st.session_state.df_analyzed['selected'] = False
        st.rerun()

st.sidebar.markdown("---")
merge_output = st.sidebar.checkbox("Merge Output?", value=False)

# Download Button Logic
# ... (Download logic would be complex, involving zipfile) ...


# --- Main Panel UI ---
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Input Data", 
    "Analyzed Data", 
    "MSNA Burst Selection", 
    "MSNA Burst Properties",
    "Baroreflex Analysis"
])

with tab1:
    st.header("Input Data")
    st.subheader("Beat Data")
    st.dataframe(st.session_state.beat)
    st.subheader("MSNA Data")
    st.dataframe(st.session_state.msna)

with tab2:
    st.header("Analyzed Data")
    if st.session_state.df_analyzed is not None:
        
        # Define the specific columns you want to show
        columns_to_show = [
            'beat_no', 
            'beat_time', 
            'RRI', 
            'burst_time', 
            'latency', 
            'amp', 
            'area',
            'max_deriv',
            'noise'
        ]
        
        # Get the full dataframe
        df_full = st.session_state.df_analyzed
        
        df_bursts_only = df_full[df_full['burst_lab'] == True].copy()

        # Filter the dataframe to only show the columns that are available
        available_cols = [col for col in columns_to_show if col in df_bursts_only.columns]
        df_display = df_bursts_only[available_cols]

        st.dataframe(df_display, hide_index=True)
    else:
        st.info("Click 'Analyze Selection' in the sidebar to generate data.")

with tab3:
    st.header("MSNA Burst Selection")
    
    # Plotting Controls
    col1, col2 = st.columns([1, 3])
    with col1:
        range_select = st.radio("Choose Range", ["30s", "60s", "All"], index=2)
    with col2:
        st.button("First")
        st.button("Next")
        st.button("Previous")
    
    # --- Main Plot ---
    # This is a skeleton of the complex 5-panel subplot from the R code
    
    fig = make_subplots(
        rows=5, cols=1, 
        shared_xaxes=True, 
        vertical_spacing=0.02,
        subplot_titles=("BP", "ECG", "RRI", "Neurogram", "Detected Bursts")
    )
    
    if st.session_state.msna is not None:
        msna_plot_df = st.session_state.msna[
            (st.session_state.msna['MSNA_time'] >= start_time) &
            (st.session_state.msna['MSNA_time'] <= end_time)
        ]
        beat_plot_df = st.session_state.beat[
            (st.session_state.beat['time'] >= start_time) &
            (st.session_state.beat['time'] <= end_time)
        ]
        
        # BP
        fig.add_trace(go.Scatter(x=msna_plot_df['MSNA_time'], y=msna_plot_df['BP'], name="BP"), row=1, col=1)
        # ECG
        fig.add_trace(go.Scatter(x=msna_plot_df['MSNA_time'], y=msna_plot_df['ECG'], name="ECG"), row=2, col=1)
        # RRI
        fig.add_trace(go.Scatter(x=beat_plot_df['time'], y=beat_plot_df['RRI'], name="RRI", line_shape='hv'), row=3, col=1)
        # Neurogram
        fig.add_trace(go.Scatter(x=msna_plot_df['MSNA_time'], y=msna_plot_df['MSNA_v_zeroed'], name="Neurogram"), row=4, col=1)
        
        # Detected Bursts (placeholder)
        # In a full port, you would add markers from st.session_state.df_analyzed
        fig.add_trace(go.Scatter(x=msna_plot_df['MSNA_time'], y=msna_plot_df['MSNA_v_zeroed'], name="Detected", mode='lines'), row=5, col=1)

        # Add burst markers if analysis is done
        if st.session_state.df_analyzed is not None:
            plot_df = st.session_state.df_analyzed
            fig.add_trace(go.Scatter(
                x=plot_df['beat_time'] + plot_df['latency'],
                y=plot_df['MSNA_max'],
                mode='markers',
                name='Bursts',
                marker=dict(color='red', size=10)
            ), row=4, col=1)


        fig.update_layout(height=900, title_text="MSNA Burst Selection", showlegend=False)
        
        # Add rangeslider to the bottom plot
        fig.update_xaxes(rangeslider=dict(visible=True), row=5, col=1)
        
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Load data to see plots.")


with tab4:
    st.header("MSNA Burst Properties")
    st.button("Toggle Selected Data")
    
    # This would contain the 4-panel scatter plots
    # This requires the interactive click-and-highlight logic,
    # which is possible but very advanced in Streamlit/Plotly.
    
    st.info("Burst property scatter plots would be displayed here.")
    if st.session_state.df_analyzed is not None:
        st.subheader("Burst Characteristics (for plotting)")
        
        plot_df = st.session_state.df_analyzed.drop(
            columns=['burst_df', '2ndDerivative', 'start_end'], errors='ignore'
        )
        
        # Example: Rise vs Fall Amplitude
        fig_char = go.Figure()
        fig_char.add_trace(go.Scatter(
            x=plot_df['rise_amp'],
            y=plot_df['fall_amp'],
            mode='markers',
            text=plot_df['beat_no']
        ))
        fig_char.update_layout(
            title="Rise vs. Fall Amplitude",
            xaxis_title="Rise Amplitude (V)",
            yaxis_title="Fall Amplitude (V)"
        )
        st.plotly_chart(fig_char, use_container_width=True)

    else:
        st.info("Run analysis to view burst properties.")

with tab5:
    st.header("Baroreflex Summary")
    
    # --- Burst Incidence Metric ---
    if st.session_state.burst_incidence is not None:
        st.metric(
            label="Overall Burst Incidence", 
            value=f"{st.session_state.burst_incidence:.1f} bursts / 100 heartbeats"
        )
    
    st.markdown("---") 

    # --- BRS Binned Analysis Section ---
    st.subheader("Baroreflex Sensitivity (BRS) - Binned Analysis")
    
    if st.session_state.brs_binned_df is not None:
        col1, col2 = st.columns(2)
        with col1:
            st.metric(
                label="BRS (Incidence)",
                value=f"{st.session_state.brs_incidence_slope:.2f} %/mmHg",
                help="The slope of the line. A more negative number means a stronger reflex."
            )
            st.metric(
                label="R² (Incidence)",
                value=f"{st.session_state.brs_incidence_r2:.2f}",
                help="How well the line fits the data (0 to 1)."
            )
        with col2:
            st.metric(
                label="BRS (Strength/Area)",
                value=f"{st.session_state.brs_strength_slope:.3f} AU/mmHg",
                help="The slope of the line for burst strength."
            )
            st.metric(
                label="R² (Strength/Area)",
                value=f"{st.session_state.brs_strength_r2:.2f}",
                help="How well the line fits the data (0 to 1)."
            )

        # --- BRS Incidence Plot ---
        binned_df = st.session_state.brs_binned_df
        slope = st.session_state.brs_incidence_slope
        intercept = binned_df['mean_incidence'].mean() - (slope * binned_df['dbp_bin'].mean())
        
        fig_brs_inc = go.Figure()
        # Add the binned data as bars
        fig_brs_inc.add_trace(go.Bar(
            x=binned_df['dbp_bin'],
            y=binned_df['mean_incidence'],
            name='Mean Incidence'
        ))
        # Add the regression line
        fig_brs_inc.add_trace(go.Scatter(
            x=binned_df['dbp_bin'],
            y=slope * binned_df['dbp_bin'] + intercept,
            mode='lines',
            name=f'Regression (Slope={slope:.2f})',
            line=dict(color='red', dash='dash')
        ))
        fig_brs_inc.update_layout(
            title="BRS: DBP vs. Burst Incidence",
            xaxis_title=f"Diastolic BP (binned by {brs_bin_size} mmHg)",
            yaxis_title="Burst Incidence (% / 100 beats)"
        )
        st.plotly_chart(fig_brs_inc, use_container_width=True)
        
        st.write("Binned Data Table:")
        st.dataframe(binned_df, hide_index=True)

    else:
        st.info("Click 'Analyze Selection' in the sidebar to generate BRS data.")

    st.markdown("---") 
    
    # --- Original Scatter Plot ---
    st.subheader("Beat-by-Beat Scatter Plot")
    if st.session_state.baroreflex_df is not None:
        st.info("This table shows the Diastolic Blood Pressure (DBP) from one heartbeat (n) aligned with the MSNA burst from the *next* heartbeat (n+1).")
        
        # Example plot: DBP vs. Burst Area for occurring bursts
        plot_df = st.session_state.baroreflex_df
        bursts_only = plot_df[plot_df['MSNA_Area_n_plus_1'] > 0]
        
        if not bursts_only.empty:
            fig_brs = go.Figure()
            fig_brs.add_trace(go.Scatter(
                x=bursts_only['DBP_n'],
                y=bursts_only['MSNA_Area_n_plus_1'],
                mode='markers'
            ))
            fig_brs.update_layout(
                title="Beat-by-Beat: DBP (Beat n) vs. MSNA Area (Beat n+1)",
                xaxis_title="DBP_n (mmHg)",
                yaxis_title="MSNA_Area_n+1 (Arbitrary Units)"
            )
            st.plotly_chart(fig_brs, use_container_width=True)
        else:
            st.warning("No bursts were found in the n+1 window to plot.")