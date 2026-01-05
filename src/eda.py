#=================================================
#           attacks_by_country
#==================================================
def attacks_by_country(df, top_n=10):
    """
    Compute the number of shark attacks for the top countries.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing a 'Country' column.
    top_n : int, optional (default=10)
        Number of countries with the highest number of attacks to return.

    Returns
    -------
    pandas.Series
        A Series indexed by country name, containing attack counts,
        sorted in descending order.
    """
    return df['Country'].value_counts().head(top_n)

#=====================================================
#           attacks_by_activity
#==========================================================
def attacks_by_activity(df):
    """
    Compute the number of shark attacks by activity.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing an 'Activity_clean' column.

    Returns
    -------
    pandas.Series
        A Series indexed by activity type, containing the top 10
        most frequent activities associated with shark attacks.
    """
    return df['Activity_clean'].value_counts().head(10)

#========================================================
#                fatality_rate
# =======================================================     
def fatality_rate(df):
    """
    Calculate the relative frequency of fatal and non-fatal shark attacks.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing a normalized 'Fatal Y/N' column
        (1 = fatal, 0 = non-fatal).

    Returns
    -------
    pandas.Series
        A Series containing the proportion of fatal and non-fatal
        shark attacks.
    """
    return df['Fatal Y/N'].value_counts(normalize=True)

#===========================================================
#             age_summary
# ===========================================================  
def age_summary(df):
    """
    Generate descriptive statistics for victim ages in shark attacks.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing an 'Age_clean' column.

    Returns
    -------
    pandas.Series
        Descriptive statistics including count, mean, standard deviation,
        minimum, quartiles, and maximum age.
    """
    return df['Age_clean'].describe()
