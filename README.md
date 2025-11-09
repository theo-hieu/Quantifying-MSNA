# Install
`pip install -r requirements.txt`

# Run
`streamlit run app.py`

# Note
All of this code was generated using Gemini and ChatGPT using: https://github.com/gefoster11/MSNA-Burst-Analysis as the basis

There is slight deviation in calculating the max_deriv for filtering the noise.
~+-0.1 difference between the Python and R code versions

There is also a slight difference in the calcuation for burst checking ~+-0.1 as well
Thus there may be slight variation in which beats are included in the analysis for burst between the two programs

The following have not been tested or validated to see if they are correct:
Heartbeat Alignment
Calculating the Burst Incidence (bursts per 100 heartbeats)
Determining Baroreflex Sensitivity (BRS)

# Reference
Foster GE, Shafer BM, Shing C. (2021) [An open-source application for the standardized burst identification from the integrated muscle sympathetic neurogram.](https://journals.physiology.org/doi/full/10.1152/jn.00397.2021) Journal of Neurophysiology. 126(5): 1831-1841.
