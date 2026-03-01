import pandas as pd
import numpy as np

# ==============================
# Step 1: Create Dataset

data = {
    'patient_id': [101,102,103,104,105,106,107,108,109,110,
                   111,112,113,114,115,101,107,115,119,120],

    'age': ['25','34',None,'45','29','38','41','27','31',
            '50','26','29',None,'40','35','45','29','38','41','33'],

    'weight': ['70','85','90',None,'75','68','82','77','80',
               '95','72','88','76','79',None,'85','70','90','78','82'],

    'blood_pressure': [120,130,140,None,110,125,135,128,118,132,
                       129,115,142,None,138,120,125,135,128,118],

    'medication': ['Aspirin','Metformin','Lisinopril',None,'Aspirin',
                   'Metformin','Lisinopril','Aspirin',None,'Metformin',
                   'Lisinopril','Aspirin',None,'Metformin','Aspirin',
                   'Aspirin','Lisinopril','Metformin','Aspirin',None],

    'insurance_provider': ['Blue Cross','Aetna','Cigna','UnitedHealth',None,
                           'Blue Cross','Aetna','Cigna','UnitedHealth',None,
                           'Blue Cross','Aetna','Cigna','UnitedHealth',None,
                           'Blue Cross','Aetna','Cigna','UnitedHealth',None]
}

df = pd.DataFrame(data)

print("==== ORIGINAL DATA ====")
print(df.head())

# ==============================
# Step 2: Inspect Data


print("\n---- DATA INFO ----")
print(df.info())

print("\n---- MISSING VALUES ----")
print(df.isnull().sum())

print("\n---- SUMMARY ----")
print(df.describe())

# ==============================
# Step 3: Data Type Conversion

df['age'] = pd.to_numeric(df['age'], errors='coerce')
df['weight'] = pd.to_numeric(df['weight'], errors='coerce')
df['insurance_provider'] = df['insurance_provider'].astype('category')

print("\n---- DATA TYPES AFTER CONVERSION ----")
print(df.dtypes)

# ==============================
# Step 4: Handle Missing Values

# Fill numeric columns with median
df['age'].fillna(df['age'].median(), inplace=True)
df['weight'].fillna(df['weight'].median(), inplace=True)
df['blood_pressure'].fillna(df['blood_pressure'].median(), inplace=True)

# Fill medication with mode
df['medication'].fillna(df['medication'].mode()[0], inplace=True)

# Add new category and fill insurance_provider
df['insurance_provider'] = df['insurance_provider'].cat.add_categories("Unknown")
df['insurance_provider'].fillna("Unknown", inplace=True)

print("\n---- MISSING VALUES AFTER CLEANING ----")
print(df.isnull().sum())

# ==============================
# Step 5: Remove Duplicates

print("\nDuplicates before removal:",
      df.duplicated(subset=['patient_id']).sum())

df.drop_duplicates(subset=['patient_id'], keep='first', inplace=True)

print("Duplicates after removal:",
      df.duplicated(subset=['patient_id']).sum())

# ==============================
# Step 6: Final Verification

print("\n==== FINAL DATA VERIFICATION ====")

print("\nFinal Shape:", df.shape)

print("\nFinal Data Types:")
print(df.dtypes)

print("\nFinal Missing Values:")
print(df.isnull().sum())

print("\nPreview of Cleaned Data:")
print(df.head())