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



from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Features and target
X = df.drop('price', axis=1)
y = df['price']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)




from sklearn.metrics import r2_score

y_pred = model.predict(X_test)

print("R2 Score:", r2_score(y_test, y_pred))