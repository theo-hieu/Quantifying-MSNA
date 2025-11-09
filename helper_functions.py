import pandas as pd
import numpy as np
from scipy.signal import butter, filtfilt
from scipy.interpolate import UnivariateSpline
from scipy.integrate import trapezoid # Replaces MESS::auc
import logging
from sklearn.linear_model import LinearRegression
from scipy.stats import linregress

# Set up logging
log = logging.getLogger(__name__)

def load_MSNA(msna_df, fs):
    """
    Prep MSNA file: Create filtered signals.
    """
    try:
        # Create filtered MSNA signal 0.05 - 4 Hz passband.
        hf = 4.0
        lf = 0.05
        nyq = 0.5 * fs
        original_x_signal = msna_df['MSNA_v'].values # Store the original signal
        
        # Bandpass filter
        b, a = butter(1, [lf / nyq, hf / nyq], btype='pass')
        msna_df['MSNA_filt'] = filtfilt(b, a, original_x_signal)
        
        # correct proportions changed by filter
        # Use LinearRegression to more accurately match R's lm()
        x_filt = msna_df['MSNA_filt'].values.reshape(-1, 1)
        y_orig = msna_df['MSNA_v'].values
        
        model_filt = LinearRegression(fit_intercept=False) 
        model_filt.fit(x_filt, y_orig)
        slope_filt = model_filt.coef_[0]
        
        msna_df['MSNA_filt'] = slope_filt * msna_df['MSNA_filt'] #+ int (R code commented this out)
        
        # Create filter for MSNA signal to remove DC offset (highpass)
        b, a = butter(1, lf / nyq, btype='high')
        msna_df['MSNA_v_zeroed'] = filtfilt(b, a, original_x_signal) 
        
        # correct proportions
        # Use LinearRegression again for the zeroed signal
        x_zeroed = msna_df['MSNA_v_zeroed'].values.reshape(-1, 1)
        
        model_zeroed = LinearRegression()
        model_zeroed.fit(x_zeroed, y_orig)
        slope_zeroed = model_zeroed.coef_[0]

        msna_df['MSNA_v_zeroed'] = slope_zeroed * msna_df['MSNA_v_zeroed']
        
        return msna_df
    except Exception as e:
        print(f"Error in load_MSNA: {e}") # Use print for simplicity
        return None

def local_maxima(beat_df, msna_df, latency, t_window):
    """
    Find local maxima in MSNA_df based on time windows from beat_df.
    """
    results = []
    
    for i, beat_row in beat_df.iterrows():
        start_time = beat_row['time'] + (latency - t_window)
        end_time = beat_row['time'] + (latency + t_window)
        
        temp2 = msna_df[
            (msna_df['MSNA_time'] >= start_time) & (msna_df['MSNA_time'] <= end_time)
        ].copy()
        
        if temp2.empty:
            results.append({
                'beat_no': i + 1, # R is 1-indexed, iterrows is 0-indexed
                'beat_time': beat_row['time'],
                'RRI': beat_row['RRI'],
                'MSNA_time': np.nan,
                'BP': np.nan,
                'ECG': np.nan,
                'MSNA_v': np.nan,
                'MSNA_filt': np.nan,
                'MSNA_v_zeroed': np.nan,
                'max_pos': np.nan,
                't_max': np.nan,
                'latency': np.nan
            })
        else:
            # .argmax() gives the integer position of the max value
            max_pos_iloc = temp2['MSNA_filt'].argmax()
            max_row = temp2.iloc[max_pos_iloc]
            
            t_max = max_row['MSNA_time']
            burst_latency = t_max - beat_row['time']
            
            temp2['beat_no'] = i + 1
            temp2['beat_time'] = beat_row['time']
            temp2['RRI'] = beat_row['RRI']
            temp2['max_pos'] = max_pos_iloc
            temp2['t_max'] = t_max
            temp2['latency'] = burst_latency
            
            results.append(temp2)

    if not results:
        return pd.DataFrame()
        
    return pd.concat(results, ignore_index=True)

def window_msna(df, msna_df, fs):
    """
    Window MSNA data around the local maxima found in df.
    """
    df2_list = []
    
    for _, row in df.iterrows():
        start_time = row['t_max'] - row['RRI'] / 2
        end_time = row['t_max'] + row['RRI'] / 2
        
        temp2 = msna_df[
            (msna_df['MSNA_time'] >= start_time) & (msna_df['MSNA_time'] <= end_time)
        ].copy()
        
        if temp2.empty or pd.isna(row['t_max']):
            df2_list.append({
                'beat_no': row['beat_no'],
                'beat_time': row['beat_time'],
                'RRI': row['RRI'],
                'burst_time': np.nan,
                'rel_time': np.nan,
                'MSNA_time': np.nan,
                'BP': np.nan,
                'ECG': np.nan,
                'MSNA_v': np.nan,
                'MSNA_v_zeroed': np.nan,
                'MSNA_filt': np.nan,
                'latency': np.nan,
                'MSNA_max': np.nan
            })
        else:
            num_elements = len(temp2)
            start_rel_time = -(row['RRI'] / 2) + 1 / fs
            step = 1 / fs
            rel_time = np.arange(num_elements) * step + start_rel_time

            temp2['beat_no'] = row['beat_no']
            temp2['beat_time'] = row['beat_time']
            temp2['RRI'] = row['RRI']
            temp2['burst_time'] = row['t_max']
            temp2['rel_time'] = rel_time
            temp2['latency'] = row['latency']
            
            # Find the MSNA_max at the exact t_max time
            try:
                msna_max_val = msna_df.loc[msna_df['MSNA_time'] == row['t_max'], 'MSNA_v_zeroed'].values[0]
            except IndexError:
                msna_max_val = np.nan
            temp2['MSNA_max'] = msna_max_val

            df2_list.append(temp2)

    if not df2_list:
        return pd.DataFrame()

    return pd.concat(df2_list, ignore_index=True)

def detect_noise(df, noise_thresh):
    """
    Identify noise spikes from 1st derivative.
    """
    def calc_max_deriv(g):
        if len(g) < 2:
            return pd.Series({'max_deriv': np.nan})
        # Use np.diff, which is equivalent to R's diff()
        deriv = np.diff(g['MSNA_v_zeroed']) / np.diff(g['MSNA_time'])
        return pd.Series({'max_deriv': np.max(deriv)})

    # Group by beat_no and apply the derivative calculation
    noise_df = df.groupby('beat_no').apply(calc_max_deriv).reset_index()
    noise_df['noise'] = noise_df['max_deriv'] > noise_thresh
    
    # Join the noise results back to the original dataframe
    temp = pd.merge(df, noise_df, on='beat_no')
    return temp

def calculate_derivatives(burst_df):
    """
    Calculates 1st and 2nd derivatives using a spline, equivalent to R's 'features' pkg.
    """
    # Sort by rel_time and remove duplicates to prepare for spline
    burst_df = burst_df.sort_values('rel_time').drop_duplicates(subset=['rel_time'])
    
    x = burst_df['rel_time'].values
    y = burst_df['MSNA_filt'].values
    
    # Spline fitting requires at least k+1 (default 3+1=4) points
    if len(x) < 4:
        # Return an empty df with expected columns if not enough points
        return pd.DataFrame(columns=[
            'deriv_time', 'MSNA_v_zeroed', 'MSNA_filt', '1stDerivative', 
            '2ndDerivative', 'updn_1d', 'v_crossing_1d', 'updn_2d', 'v_crossing_2d'
        ])
    
    # s=None forces interpolation (equivalent to R's smooth.spline default)
    spl = UnivariateSpline(x, y, s=0)
    
    # Calculate derivatives at the original x points
    d1 = spl.derivative(n=1)(x)
    d2 = spl.derivative(n=2)(x)
    
    # Recreate the structure from the R code
    deriv_df = pd.DataFrame({
        'deriv_time': x,
        'MSNA_v_zeroed': burst_df['MSNA_v_zeroed'],
        'MSNA_filt': y,
        '1stDerivative': d1,
        '2ndDerivative': d2
    })
    
    deriv_df['updn_1d'] = np.sign(np.diff(np.sign(deriv_df['1stDerivative']), prepend=0))
    deriv_df['v_crossing_1d'] = np.abs(deriv_df['updn_1d']) * deriv_df['MSNA_filt']
    deriv_df['updn_2d'] = np.sign(np.diff(np.sign(deriv_df['2ndDerivative']), prepend=0))
    deriv_df['v_crossing_2d'] = np.abs(deriv_df['updn_2d']) * deriv_df['MSNA_filt']
    
    return deriv_df

def find_start_end(deriv_df, burst_threshold, snr):
    """
    Identify burst Start and End from derivative dataframe.
    """
    start_df = deriv_df[deriv_df['deriv_time'] <= 0]
    end_df = deriv_df[deriv_df['deriv_time'] >= 0]
    
    # Determine start
    start_candidates = start_df[start_df['updn_1d'] > 0]
    if not start_candidates.empty:
        start_row = start_candidates.iloc[-1].copy() # Get last row
    else:
        start_row = start_df.iloc[0].copy() # Get first row
    start_row['POI'] = 'start'
    
    # Determine end
    end_candidates = end_df[end_df['updn_1d'] > 0]
    if not end_candidates.empty:
        end_row = end_candidates.iloc[0].copy() # Get first row
    else:
        end_row = end_df.iloc[-1].copy() # Get last row
    end_row['POI'] = 'end'

    return pd.DataFrame([start_row, end_row])

def get_burst_characteristics(group):
    """
    Helper function to be applied to each grouped beat.
    It extracts the nested dataframes and calculates characteristics.
    """
    burst_df = group['burst_df']
    deriv_df = group['2ndDerivative']
    start_end_df = group['start_end']
    msna_max = group['MSNA_max']
    
    start_t = start_end_df.loc[start_end_df['POI'] == 'start', 'deriv_time'].values[0]
    end_t = start_end_df.loc[start_end_df['POI'] == 'end', 'deriv_time'].values[0]
    
    start_v = start_end_df.loc[start_end_df['POI'] == 'start', 'MSNA_v_zeroed'].values[0]
    end_v = start_end_df.loc[start_end_df['POI'] == 'end', 'MSNA_v_zeroed'].values[0]

    rise_amp = msna_max - start_v
    rise_slope = rise_amp / abs(start_t) if start_t != 0 else np.nan
    
    fall_amp = msna_max - end_v
    fall_slope = fall_amp / abs(end_t) if end_t != 0 else np.nan
    
    # Determine burst area using trapezoidal rule (equivalent to MESS::auc)
    temp = burst_df[
        (burst_df['rel_time'] >= start_t) & (burst_df['rel_time'] <= end_t)
    ].copy()
    
    if not temp.empty:
        temp['MSNA_v_adj'] = temp['MSNA_v_zeroed'] - min(start_v, end_v)
        temp['MSNA_v_adj'] = temp['MSNA_v_adj'] - temp['MSNA_v_adj'].min() # Normalize to 0
        
        # Ensure data is sorted by time for integration
        temp = temp.sort_values('MSNA_time')
        area = trapezoid(temp['MSNA_v_adj'], temp['MSNA_time'])
    else:
        area = 0

    return pd.Series({
        'start_t': start_t,
        'start_v': start_v,
        'rise_amp': rise_amp,
        'rise_slope': rise_slope,
        'end_t': end_t,
        'end_v': end_v,
        'fall_amp': fall_amp,
        'fall_slope': fall_slope,
        'area': area,
        'amp': max(rise_amp, fall_amp) # Added 'amp' for convenience
    })

def calculate_beat_by_beat_bp(beat_df, msna_df):
    """
    Finds the SBP and DBP for each cardiac cycle defined in beat_df.
    """
    bp_data = []
    # Ensure 'time' is sorted for correct windowing
    beat_df = beat_df.sort_values('time').reset_index()

    for i in range(len(beat_df) - 1): # Stop one beat early (no RRI for last beat)
        row = beat_df.iloc[i]
        start_time = row['time']
        # The end of this cycle is the start of the next one
        end_time = beat_df.iloc[i+1]['time'] 
        
        # Get the BP signal within this single cardiac cycle
        bp_window = msna_df[
            (msna_df['MSNA_time'] >= start_time) & 
            (msna_df['MSNA_time'] < end_time)
        ]['BP']
        
        if not bp_window.empty:
            bp_data.append({
                'beat_time': start_time,
                'RRI': row['RRI'],
                'SBP': bp_window.max(),
                'DBP': bp_window.min()
            })

    return pd.DataFrame(bp_data)

def calculate_brs(baroreflex_df, bin_size_mmhg):
    """
    Bins DBP data and calculates the slope (BRS) for
    Burst Incidence and Burst Strength (Area).
    """
    if baroreflex_df.empty:
        return pd.DataFrame(), np.nan, np.nan, np.nan, np.nan

    # 1. Create DBP bins
    min_dbp = np.floor(baroreflex_df['DBP_n'].min())
    max_dbp = np.ceil(baroreflex_df['DBP_n'].max())
    
    # Create bin edges
    bins = np.arange(min_dbp, max_dbp + bin_size_mmhg, bin_size_mmhg)
    
    # Create bin labels (midpoints of the bins)
    bin_labels = bins[:-1] + (bin_size_mmhg / 2)
    
    # Use pd.cut to assign each row to a DBP bin
    baroreflex_df['dbp_bin'] = pd.cut(
        baroreflex_df['DBP_n'], 
        bins=bins, 
        labels=bin_labels, 
        right=False
    )
    
    # 2. Compute mean MSNA metrics within each bin
    # We must convert boolean 'MSNA_Presence' to int (1/0) for averaging
    baroreflex_df['MSNA_Presence_n_plus_1'] = baroreflex_df['MSNA_Presence_n_plus_1'].astype(int)
    
    # Group by the bin labels and calculate means
    binned_data = baroreflex_df.groupby('dbp_bin', as_index=False).agg(
        mean_incidence=('MSNA_Presence_n_plus_1', 'mean'),
        mean_area=('MSNA_Area_n_plus_1', 'mean'),
        n_beats=('DBP_n', 'count')
    )
    
    # Convert incidence to "bursts / 100 heartbeats"
    binned_data['mean_incidence'] = binned_data['mean_incidence'] * 100
    
    # Drop bins with no data
    binned_data = binned_data.dropna()
    
    binned_data['dbp_bin'] = binned_data['dbp_bin'].astype(float)
    # 3. Extract the slope (BRS)
    # We only want to run regression on bins with actual bursts
    binned_data_with_bursts = binned_data[binned_data['mean_area'] > 0]
    
    # Calculate BRS for Incidence
    if len(binned_data) > 1:
        reg_inc = linregress(
            x=binned_data['dbp_bin'], 
            y=binned_data['mean_incidence']
        )
        brs_incidence_slope = reg_inc.slope
        brs_incidence_r2 = reg_inc.rvalue**2
    else:
        brs_incidence_slope = np.nan
        brs_incidence_r2 = np.nan

    # Calculate BRS for Strength (Area)
    if len(binned_data_with_bursts) > 1:
        reg_str = linregress(
            x=binned_data_with_bursts['dbp_bin'], 
            y=binned_data_with_bursts['mean_area']
        )
        brs_strength_slope = reg_str.slope
        brs_strength_r2 = reg_str.rvalue**2
    else:
        brs_strength_slope = np.nan
        brs_strength_r2 = np.nan

    return binned_data, brs_incidence_slope, brs_strength_slope, brs_incidence_r2, brs_strength_r2

# --- Plotting Helper Functions ---

def vline(x):
    """Equivalent to R's vline function for Plotly shapes."""
    return {
        'type': 'line',
        'y0': 0,
        'y1': 1,
        'yref': 'paper',
        'x0': x,
        'x1': x,
        'line': {'color': 'red', 'dash': 'dot', 'width': 1}
    }

def hline(y):
    """Equivalent to R's hline function for Plotly shapes."""
    return {
        'type': 'line',
        'x0': 0,
        'x1': 1,
        'xref': 'paper',
        'y0': y,
        'y1': y,
        'line': {'color': 'red', 'dash': 'dot', 'width': 1}
    }

def latent_line(y):
    """Equivalent to R's latent_line function for Plotly shapes."""
    return {
        'type': 'line',
        'x0': 0,
        'x1': 1,
        'xref': 'paper',
        'y0': y,
        'y1': y,
        'line': {'color': 'red', 'dash': 'dash', 'width': 1}
    }