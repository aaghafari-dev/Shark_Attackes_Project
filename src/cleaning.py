import pandas as pd
import numpy as np
import re

# -------------------------------
#   clean age column 
# -------------- -----------------

def clean_age(df):
    """
    Clean and standardize the 'Age' column of a shark attack dataset.

    This function parses heterogeneous age representations (strings,
    ranges, decades, months, and symbols) and converts them into a
    numerical age in years. Ambiguous or non-age entries are set to NaN.
    A new column 'Age_clean' is created, leaving the original 'Age'
    column unchanged.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing an 'Age' column with mixed-format entries.

    Returns
    -------
    pandas.DataFrame
        The input DataFrame with an additional column 'Age_clean'
        containing cleaned numerical ages.
    """
    
    def parse_age(x):
        if pd.isna(x):
            return np.nan
        
        x = str(x).lower().strip()
        
        # obvious non-age entries
        if x in [
            '', ' ', 'nan', '?', 'x', 'm', 'f',
            'adult', 'elderly', 'young', 'teen', 'teens',
            '"young"', '"middle-age"', '(adult)'
        ]:
            return np.nan
        
        # months → years
        if 'month' in x:
            nums = re.findall(r'\d+', x)
            if nums:
                return round(int(nums[0]) / 12, 2)
            return np.nan
        
        # multiple people or ambiguous ranges → NaN
        if any(sep in x for sep in ['&', ',', ' or ', ' to ', '/']):
            return np.nan
        
        # plus sign (e.g. 50+)
        if '+' in x:
            nums = re.findall(r'\d+', x)
            return float(nums[0]) if nums else np.nan
        
        # decades (20s, 30s, mid-30s, 60's)
        if 's' in x:
            nums = re.findall(r'\d+', x)
            if nums:
                return float(nums[0]) + 5
            return np.nan
        
        # single numeric age
        nums = re.findall(r'\d+', x)
        if len(nums) == 1:
            return float(nums[0])
        
        return np.nan

    # IMPORTANT: explicit reference to 'Age'
    df['Age_clean'] = df['Age'].apply(parse_age)
    
    return df


# -------------------------------
# Clean Activity columns
# -------------------------------
def clean_activity(activity):
    """
    Normalize and categorize shark attack activity descriptions.

    This function maps free-text activity descriptions to a reduced
    set of standardized activity categories such as 'surfing',
    'swimming', 'diving', and 'fishing'. Unrecognized or unknown
    activities are categorized as 'other' or set to NaN.

    Parameters
    ----------
    activity : str or NaN
        Raw activity description from the dataset.

    Returns
    -------
    str or numpy.nan
        Cleaned activity category or NaN if the activity is unknown
        or invalid.
    """
    if pd.isna(activity):
        return np.nan
    
    activity = activity.lower()

    if any(k in activity for k in ['surf']):
        return 'surfing'
    elif any(k in activity for k in ['swim', 'bathing', 'wading']):
        return 'swimming'
    elif any(k in activity for k in ['diving', 'scuba', 'snorkel']):
        return 'diving'
    elif any(k in activity for k in ['fish', 'spearfish']):
        return 'fishing'
    elif any(k in activity for k in ['kayak', 'canoe', 'boat']):
        return 'boating'
    elif any(k in activity for k in ['walk', 'standing']):
        return 'standing'
    elif 'unknown' in activity or activity == 'nan':
        return np.nan
    else:
        return 'other'

# ----------------------------
#       clean country column 
# -------------- -----------------
import re

def clean_country(df):
    """
    Clean and standardize country names in the shark attack dataset.

    This function normalizes country names by:
    - Converting text to uppercase and trimming whitespace
    - Removing non-alphabetical characters
    - Resolving common aliases and abbreviations
    - Replacing invalid placeholders with NaN
    - Applying consistent title-case formatting

    The cleaned values overwrite the original 'Country' column.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing a 'Country' column with inconsistent naming.

    Returns
    -------
    pandas.DataFrame
        The input DataFrame with a cleaned and standardized 'Country'
        column.
    """
    # 1. Convert safely to string and normalize
    country = (
        df['Country']
        .astype(str)
        .str.strip()
        .str.upper()
    )
    
    # 2. Remove non-letter characters (except spaces)
    country = country.str.replace(r'[^A-Z\s]', '', regex=True)
    
    # 3. Normalize multiple spaces
    country = country.str.replace(r'\s+', ' ', regex=True)
    
    # 4. Standardize common country aliases
    country = country.replace({
        'USA': 'United States',
        'U S A': 'United States',
        'UNITED STATES OF AMERICA': 'United States',
        'US': 'United States',
        'U S': 'United States',
        'ENGLAND': 'United Kingdom',
        'SCOTLAND': 'United Kingdom',
        'WALES': 'United Kingdom',
        'UK': 'United Kingdom',
        'U K': 'United Kingdom',
        'CZECH REPUBLIC': 'Czech Republic',
        'RUSSIA': 'Russia',
        'SOUTH AFRICA': 'South Africa'
    })
    
    # 5. Replace invalid placeholders with NaN
    invalid = ['UNKNOWN', 'NAN', 'NONE', '', '?']
    country = country.replace(invalid, np.nan)
    
    # 6. Final formatting
    df['Country'] = country.str.title()
    
    return df
        

