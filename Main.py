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



import matplotlib.pyplot as plt

# Price distribution
df['price'].hist()
plt.title("Price Distribution")
plt.show()

# Price vs Area
plt.scatter(df['total_sqft'], df['price'])
plt.xlabel("Total Sqft")
plt.ylabel("Price")
plt.show()




# Price per sqft
df['price_per_sqft'] = df['price'] / df['total_sqft']

# Convert location into numbers (simple encoding)
df['location'] = df['location'].astype('category').cat.codes