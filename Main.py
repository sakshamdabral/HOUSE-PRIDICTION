import pandas as pd

df = pd.read_csv(r"C:\Users\saksh\Downloads\archive (1)\bengaluru_house_prices.csv")

print(df.head())
print(df.info())
print(df.describe())


df = df.drop(['area_type', 'society', 'balcony', 'availability'], axis=1)

# Remove missing values
df = df.dropna()

# Convert total_sqft to numeric
df['total_sqft'] = pd.to_numeric(df['total_sqft'], errors='coerce')
df = df.dropna()

# Convert size to BHK
df['bhk'] = df['size'].apply(lambda x: int(x.split(' ')[0]))
df = df.drop('size', axis=1)

#  Improvement
df = df.drop_duplicates()


#EDA IMPROVE

df['price'].hist()
plt.show()

df['bhk'].hist()
plt.show()


# FEATURE preprocessing
df = df.dropna()
df['total_sqft'] = pd.to_numeric(df['total_sqft'], errors='coerce')
df = df.dropna()

df['bhk'] = df['size'].apply(lambda x: int(x.split(' ')[0]))
df = df.drop('size', axis=1)

#IMPROVE
df['bhk_per_sqft'] = df['bhk'] / df['total_sqft']



