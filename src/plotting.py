import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D


def plot_top_categories(series, title, xlabel, ylabel, top_n=10):
    """
    Plot a bar chart of the most frequent categories in a pandas Series.

    Parameters
    ----------
    series : pandas.Series
        Categorical data to be counted and visualized.
    title : str
        Title of the plot.
    xlabel : str
        Label for the x-axis.
    ylabel : str
        Label for the y-axis.
    top_n : int, optional (default=10)
        Number of top categories to display.

    Returns
    -------
    None
        Displays a bar chart of category frequencies.
    """
    data = series.value_counts().head(top_n)
    data.plot(kind="bar", figsize=(8,4))
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.show()

def plot_histogram(series, bins, title, xlabel):
    """
    Plot a histogram for a numerical pandas Series.

    Parameters
    ----------
    series : pandas.Series
        Numerical data to be plotted.
    bins : int or sequence
        Number of histogram bins or bin edges.
    title : str
        Title of the histogram.
    xlabel : str
        Label for the x-axis.

    Returns
    -------
    None
        Displays a histogram of the input data.
    """
    plt.figure(figsize=(6,4))
    plt.hist(series.dropna(), bins=bins)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Count")
    plt.show()


#--------------- Pie Chart with Labels Inside Slices ---------------

def plot_pie(series, title):
    """
    Plot a pie chart with category labels and percentages displayed
    inside each slice.

    Parameters
    ----------
    series : pandas.Series
        Categorical data to visualize.
    title : str
        Title of the pie chart.

    Returns
    -------
    None
        Displays a labeled pie chart.
    """
    counts = series.value_counts()
    labels = counts.index

    def make_autopct(labels):
        def autopct(pct):
            total = counts.sum()
            val = int(round(pct * total / 100.0))
            label = labels[autopct.i]
            autopct.i += 1
            return f"{label}\n{pct:.1f}%"
        autopct.i = 0
        return autopct

    counts.plot(
        kind="pie",
        autopct=make_autopct(labels),
        startangle=90,
        figsize=(6, 6),
        legend=False
    )

    plt.title(title)
    plt.ylabel("")
    plt.axis("equal")
    plt.show()

#--------------------------------------
#        2D plotting functions
#-------------------------

def plot_country_attack_vs_fatality(df, top_n=10):
    """
    Plot a 2D scatter plot showing the relationship between the number
    of shark attacks and fatality rate for the top countries.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing 'Country' and 'Fatal Y/N' columns.
    top_n : int, optional (default=10)
        Number of countries with the highest attack counts to include.

    Returns
    -------
    None
        Displays a scatter plot with country labels.
    """
    summary = (
        df.groupby('Country')
        .agg(
            attacks=('Fatal Y/N', 'count'),
            fatal_rate=('Fatal Y/N', 'mean')
        )
        .dropna()
        .sort_values('attacks', ascending=False)
        .head(top_n)
    )

    plt.figure(figsize=(8, 6))
    plt.scatter(summary['attacks'], summary['fatal_rate'] * 100)
    
    for country in summary.index:
        plt.text(
            summary.loc[country, 'attacks'],
            summary.loc[country, 'fatal_rate'] * 100,
            country,
            fontsize=9
        )

    plt.xlabel('Number of Attacks')
    plt.ylabel('Fatality Rate (%)')
    plt.title('Attack Frequency vs Fatality Rate by Country')
    plt.show()
#==============================================
#   Activity × Fatality Rate Bar Plot
#===============================================
def plot_activity_fatality_rate(df):
    summary = (
        df.groupby('Activity_clean')['Fatal Y/N']
        .mean()
        .dropna()
        .sort_values(ascending=False)
    )

    plt.figure(figsize=(8, 5))
    summary.plot(kind='bar')
    plt.ylabel('Fatality Rate')
    plt.title('Fatality Rate by Activity')
    plt.show()
#=======================================================
#       Box Plot: Age vs Fatality   
#===================================================== 
def plot_age_vs_fatality(df):
    """
    Compare age distributions between fatal and non-fatal shark attacks
    using a box plot.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing 'Age_clean' and 'Fatal Y/N' columns.

    Returns
    -------
    None
        Displays a box plot comparing age distributions.
    """
    data = [
        df.loc[df['Fatal Y/N'] == 0, 'Age_clean'].dropna(),
        df.loc[df['Fatal Y/N'] == 1, 'Age_clean'].dropna()
    ]

    plt.figure(figsize=(6, 5))
    plt.boxplot(data, labels=['Non-Fatal', 'Fatal'])
    plt.ylabel('Age')
    plt.title('Age Distribution: Fatal vs Non-Fatal Attacks')
    plt.show()
#--------------------------------------------------------
#   3D Bar Plot: Country × Activity × Fatality Rate
#------------------------------------------------------
def plot_3d_country_activity_fatality_bar(
    df, top_n_countries=5, top_n_activities=5
):
    """
    Create a 3D bar plot showing fatality rates as a function of
    country and activity.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing 'Country', 'Activity_clean', and 'Fatal Y/N'.
    top_n_countries : int, optional (default=5)
        Number of countries with the highest attack counts to include.
    top_n_activities : int, optional (default=5)
        Number of most frequent activities to include.

    Returns
    -------
    None
        Displays a 3D bar plot of fatality rates.
    """
    # -----------------------------
    # Select top countries & activities
    # -----------------------------
    top_countries = df['Country'].value_counts().head(top_n_countries).index
    top_activities = df['Activity_clean'].value_counts().head(top_n_activities).index

    data = df[
        df['Country'].isin(top_countries)
        & df['Activity_clean'].isin(top_activities)
    ]

    # -----------------------------
    # Aggregate fatality rate
    # -----------------------------
    grouped = (
        data
        .groupby(['Country', 'Activity_clean'])['Fatal Y/N']
        .mean()
        .reset_index()
    )

    # -----------------------------
    # Encode categories to positions
    # -----------------------------
    x_labels = grouped['Country'].unique()
    y_labels = grouped['Activity_clean'].unique()

    x_pos = np.arange(len(x_labels))
    y_pos = np.arange(len(y_labels))

    xpos, ypos = np.meshgrid(x_pos, y_pos, indexing="ij")
    zpos = np.zeros_like(xpos)

    dx = dy = 0.5
    dz = grouped['Fatal Y/N'].values

    # -----------------------------
    # Plot
    # -----------------------------
    fig = plt.figure(figsize=(22, 15))
    ax = fig.add_subplot(111, projection='3d')

    ax.bar3d(
        xpos.flatten(),
        ypos.flatten(),
        zpos.flatten(),
        dx,
        dy,
        dz,
        shade=True
    )

    # -----------------------------
    # Axis labels (FIXED Z LABEL)
    # -----------------------------
    ax.set_xlabel("Country", labelpad=50)
    ax.set_ylabel("Activity", labelpad=30)

    # Reliable Z-axis label placement
    ax.set_zlabel("Fatality Rate", labelpad=15)

    # Fallback in case Matplotlib hides it
    ax.text2D(
        0.02, 0.5,
        "Fatality Rate",
        transform=ax.transAxes,
        rotation=90,
        va='center'
    )

    # -----------------------------
    # Ticks
    # -----------------------------
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels, rotation=45, ha='right')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels)

    # -----------------------------
    # View & layout
    # -----------------------------
    ax.view_init(elev=50, azim=135)
    plt.tight_layout()
    plt.show()

#=========================
#   plot_3d_age_activity_fatality_bar
# =============================
def plot_3d_age_activity_fatality_bar(df, top_n_activities=5):
    """
    3D bar plot: Age Group × Activity × Fatality
    
    Create a 3D bar plot showing the number of shark attacks
    across age groups, activities, and fatality outcomes.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing 'Age_clean', 'Activity_clean', and 'Fatal Y/N'.
    top_n_activities : int, optional (default=5)
        Number of most frequent activities to include.

    Returns
    -------
    None
        Displays a 3D bar plot of attack counts.
    """
    
    df = df.dropna(subset=['Age_clean'])

    df['AgeGroup'] = pd.cut(
        df['Age_clean'],
        bins=[0, 12, 18, 30, 45, 60, 100],
        labels=['Child', 'Teen', 'Young Adult', 'Adult', 'Middle Age', 'Senior']
    )

    top_activities = df['Activity_clean'].value_counts().head(top_n_activities).index
    data = df[df['Activity_clean'].isin(top_activities)]

    grouped = (
        data.groupby(['AgeGroup', 'Activity_clean', 'Fatal Y/N'])
        .size()
        .reset_index(name='Count')
    )

    fig = plt.figure(figsize=(18, 12))
    ax = fig.add_subplot(111, projection='3d')

    x_labels = grouped['AgeGroup'].astype(str).unique()
    y_labels = grouped['Activity_clean'].unique()

    x_map = {v: i for i, v in enumerate(x_labels)}
    y_map = {v: i for i, v in enumerate(y_labels)}

    xs = grouped['AgeGroup'].astype(str).map(x_map)
    ys = grouped['Activity_clean'].map(y_map)
    zs = np.zeros(len(grouped))
    dx = dy = 0.4
    dz = grouped['Count']

    ax.bar3d(xs, ys, zs, dx, dy, dz)

    ax.set_xticks(range(len(x_labels)))
    ax.set_xticklabels(x_labels, rotation=30)
    ax.set_yticks(range(len(y_labels)))
    ax.set_yticklabels(y_labels)

    ax.set_xlabel("Age Group")
    ax.set_ylabel("Activity_clean")
    ax.set_zlabel("Number of Attacks")
    ax.set_title("3D Bar: Age × Activity × Fatality")

    plt.tight_layout()
    plt.show()

#--------------------------
#       2D HEATMAP: Activity × Fatality Heatmap  
# #------------------------

def plot_activity_fatality_heatmap(df):
    """
    Plot a heatmap showing the frequency of fatal and non-fatal
    shark attacks by activity.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing 'Activity_clean' and 'Fatal Y/N'.

    Returns
    -------
    None
        Displays a heatmap of activity versus fatality.
    """
    pivot = pd.crosstab(df['Activity_clean'], df['Fatal Y/N'])

    plt.figure(figsize=(8, 6))
    sns.heatmap(pivot, annot=True, fmt='d', cmap='Reds')

    plt.title("Heatmap: Activity vs Fatality")
    plt.xlabel("Fatal (1=Yes, 0=No)")
    plt.ylabel("Activity")
    plt.tight_layout()
    plt.show()
#======================================
#        Country × Activity Heatmap  
#==========================================
def plot_country_activity_heatmap(df, top_n=10):
    """
    Plot a heatmap of shark attack frequencies by country and activity.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing 'Country' and 'Activity_clean'.
    top_n : int, optional (default=10)
        Number of most frequent countries and activities to include.

    Returns
    -------
    None
        Displays a country × activity heatmap.
    """
    top_countries = df['Country'].value_counts().head(top_n).index
    top_activities = df['Activity_clean'].value_counts().head(top_n).index

    data = df[
        df['Country'].isin(top_countries) &
        df['Activity_clean'].isin(top_activities)
    ]

    pivot = pd.crosstab(data['Country'], data['Activity_clean'])

    plt.figure(figsize=(10, 6))
    sns.heatmap(pivot, cmap='Blues')

    plt.title("Heatmap: Country × Activity")
    plt.tight_layout()
    plt.show()

             

