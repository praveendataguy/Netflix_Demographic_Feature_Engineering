"""
-------------------------------------------------------------------------------
PROJECT: Netflix Content Strategy & Demographic Analysis
MODULE: Data Preprocessing and Feature Engineering
DESCRIPTION:
    This script automates the cleaning and transformation of the Netflix
    titles dataset. Key operations include handling missing values,
    formatting temporal data, extracting primary geographic origins, and
    mapping content ratings to specific target age demographics for
    downstream visualization.
DEPENDENCIES: pandas
-------------------------------------------------------------------------------
"""

import pandas as pd

# =============================================================================
# 1. DATA INGESTION
# =============================================================================

# # Load the raw dataset from CSV
data = pd.read_csv('data/netflix_titles.csv')

## Preliminary inspection of the first 5 records
print(data.head())

# =============================================================================
# 2. DATA CLEANING & DIMENSIONALITY REDUCTION
# =============================================================================

# # Output structural summary and null-count metadata
print(data.info())

# # Remove low-utility or high-cardinality columns for this analysis
data.drop(columns=['show_id', 'cast', 'director', 'description'], inplace=True)

# Impute missing 'country' values using the most frequent occurrence (Mode)
data['country'] = data['country'].fillna(data['country'].mode()[0])

# Execute row-wise deletion for any remaining missing values
data.dropna(inplace=True)

# =============================================================================
# 3. FEATURE ENGINEERING: TEMPORAL & GEOGRAPHIC
# =============================================================================

# Standardize 'date_added' into datetime objects, coercing invalid formats to NaT
data['date_added'] = pd.to_datetime(data['date_added'], errors='coerce')

# Country Column
# Extract 'principal_country' by isolating the first entry in multi-country lists
data['principal_country'] = data['country'].apply(lambda x: x.split(",")[0])

# =============================================================================
# 4. FEATURE ENGINEERING: DEMOGRAPHIC MAPPING
# =============================================================================

# Define a dictionary to map industry ratings to simplified age categories
ratings_ages = {
    'TV-PG': 'Older Kids',
    'TV-MA': 'Adults',
    'TV-Y7-FV': 'Older Kids',
    'TV-Y7': 'Older Kids',
    'TV-14': 'Teens',
    'R': 'Adults',
    'TV-Y': 'Kids',
    'NR': 'Adults',
    'PG-13': 'Teens',
    'TV-G': 'Kids',
    'PG': 'Older Kids',
    'G': 'Kids',
    'UR': 'Adults',
    'NC-17': 'Adults'
}

# Generate a new 'ages' feature based on the categorical rating map
data['ages'] = data['rating'].replace(ratings_ages)

# Verify unique demographic categories generated
print(data['ages'].unique())

# =============================================================================
# 5. FINAL DATA VALIDATION
# =============================================================================

# Display processed dataframe head for final verification
print(data.head())