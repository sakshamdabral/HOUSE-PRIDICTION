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

#MODEL TRAINNING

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

#MODEL TESING 
from sklearn.metrics import r2_score

y_pred = model.predict(X_test)

print( r2_score(y_test, y_pred))





