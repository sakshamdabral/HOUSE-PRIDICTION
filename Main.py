import pandas as pd

df = pd.read_csv(r"C:\Users\saksh\Downloads\archive (1)\bengaluru_house_prices.csv")

print(df.head())
print(df.info())
print(df.describe())




# Drop unnecessary columns
df = df.drop(['area_type', 'society', 'balcony', 'availability'], axis=1)

df = df.dropna()

# Convert sqft to numeric
df['total_sqft'] = pd.to_numeric(df['total_sqft'], errors='coerce')


df = df.dropna()

# Convert size to BHK
df['bhk'] = df['size'].apply(lambda x: int(x.split(' ')[0]))


df = df.drop('size', axis=1)