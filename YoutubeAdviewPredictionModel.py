import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, Normalizer
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import joblib
import re
from keras.models import Sequential
from keras.layers import Dense
from keras.models import load_model

# Load and preprocess data
print("Loading and preprocessing data...")
trainData = pd.read_csv("https://drive.google.com/uc?export=download&id=1Dv-HF10AUUA03AO_cQvar462eXawk0iQ")

# Checking the shape of our training data csv file
print(f"Shape of training data: {trainData.shape}")

# Checking the data types of each column
print(f"Data types:\n{trainData.dtypes}")

# Remove videos with adview greater than 2000000 as outlier
trainData = trainData[trainData["adview"] < 2000000]

# Removing character "F" present in data
trainData = trainData.dropna()
trainData = trainData[trainData['views'] != 'F']
trainData = trainData[trainData['likes'] != 'F']
trainData = trainData[trainData['dislikes'] != 'F']
trainData = trainData[trainData['comment'] != 'F']

# Cleaning the data
category = {'A':1, 'B':2, 'C':3, 'D':4, 'E':5, 'F':6, 'G':7, 'H':8} 
trainData['category'] = trainData['category'].map(category)

# Convert values to integers
trainData["views"] = pd.to_numeric(trainData["views"])
trainData["comment"] = pd.to_numeric(trainData["comment"])
trainData["likes"] = pd.to_numeric(trainData["likes"])
trainData["dislikes"] = pd.to_numeric(trainData["dislikes"])
trainData["adview"] = pd.to_numeric(trainData["adview"])

# Encoding features
from sklearn.preprocessing import LabelEncoder
trainData['duration'] = LabelEncoder().fit_transform(trainData['duration'])
trainData['vidid'] = LabelEncoder().fit_transform(trainData['vidid'])
trainData['published'] = LabelEncoder().fit_transform(trainData['published'])

# Visualising correlation using heatmaps
plt.figure(figsize=(6, 4))
sns.heatmap(trainData.corr(), mask=np.zeros_like(trainData.corr(), dtype=bool), cmap=sns.diverging_palette(220, 10, as_cmap=True), square=True, annot=True)
plt.title("Correlation Heatmap")
plt.savefig("diagrams/correlation_heatmap.png")
plt.show()

# Plotting distributions of features
trainData.hist(["category"])
plt.suptitle("Feature Distributions")
plt.savefig("diagrams/feature_distributions.png")
plt.show()

# after data cleaning, printing first few data
print(trainData.head())

# Splitting the data into train and test sets
X = trainData.drop(['adview'], axis=1)
# X = trainData.drop(['vivid'] ,axis = 1)
y = pd.DataFrame(data = trainData.iloc[:, 1].values, columns = ['target'])
xTrain, xTest, yTrain, yTest = train_test_split(X, y, test_size=0.2, random_state=0)

print(trainData.head())


# Standardizing the data
# scaler = MinMaxScaler()
scaler  = StandardScaler()
xTrain = scaler.fit_transform(xTrain)
xTest = scaler.transform(xTest)

xTrain.mean()

# Linear Regression
print("\n--- Linear Regression ---")
lr = LinearRegression()
lr.fit(xTrain, yTrain)
lrPred = lr.predict(xTest)
lrMse = mean_squared_error(yTest, lrPred)
lrMae = mean_absolute_error(yTest, lrPred)
rootlrMse = np.sqrt(lrMse)
print(f"Linear Regression Mean Squared Error: {lrMse}")
print(f"Linear Regression Mean Absolute Error: {lrMae}")
print(f"Linear Regression Root Mean Squared Error: {rootlrMse}")
joblib.dump(lr, 'models_dataFiles/linear_regression_model.pkl')

# # Support Vector Regressor
# print("\n--- Support Vector Regressor ---")
# svr = SVR()
# svr.fit(xTrain, yTrain)
# svrPred = svr.predict(xTest)
# svrMse = mean_squared_error(yTest, svrPred)
# svrMae = mean_absolute_error(yTest, svrPred)
# rootsvrMse = np.sqrt(svrMse)
# print(f"SVR Mean Squared Error: {svrMse}")
# print(f"SVR Mean Absolute Error: {svrMae}")
# print(f"SVR Root Mean Squared Error: {rootsvrMse}")
# joblib.dump(svr, 'models_dataFiles/svr_model.pkl')

# Decision Tree Regressor
print("\n--- Decision Tree Regressor ---")

dtr = DecisionTreeRegressor()
dtr.fit(xTrain, yTrain)
dtrPred = dtr.predict(xTest)
dtrMse = mean_squared_error(yTest, dtrPred)
dtrMae = mean_absolute_error(yTest, dtrPred)
rootdtrMse = np.sqrt(dtrMse)
print(f"Decision Tree Regressor Mean Squared Error: {dtrMse}")
print(f"Decision Tree Regressor Mean Absolute Error: {dtrMae}")
print(f"Decision Tree Regressor Root Mean Squared Error: {rootdtrMse}")
joblib.dump(dtr, 'models_dataFiles/decision_tree_model.pkl')

# Random Forest Regressor
print("\n--- Random Forest Regressor ---")
rfr = RandomForestRegressor(n_estimators=200, max_depth = 25, min_samples_split=15, min_samples_leaf=2)
rfr.fit(xTrain, yTrain)
rfrPred = rfr.predict(xTest)
rfrMse = mean_squared_error(yTest, rfrPred)
rfrMae = mean_absolute_error(yTest, rfrPred)
rootrfrMse = np.sqrt(rfrMse)
print(f"Random Forest Regressor Mean Squared Error: {rfrMse}")
print(f"Random Forest Regressor Mean Absolute Error: {rfrMae}")
print(f"Random Forest Regressor Root Mean Squared Error: {rootrfrMse}")
joblib.dump(rfr, 'models_dataFiles/random_forest_model.pkl')

# ANN Implementation
print("\n--- Artificial Neural Network ---")
ann = Sequential()
ann.add(Dense(6, input_dim=xTrain.shape[1], activation='relu'))
ann.add(Dense(6, activation='relu'))
ann.add(Dense(1))
ann.compile(loss='mean_squared_error', optimizer='adam')
ann.fit(xTrain, yTrain, epochs=100, batch_size=32, validation_data=(xTest, yTest))
annPred = ann.predict(xTest)
annMse = mean_squared_error(yTest, annPred)
annMae = mean_absolute_error(yTest, annPred)
rootannMse = np.sqrt(annMse)
print(f"ANN Mean Squared Error: {annMse}")
print(f"ANN Mean Absolute Error: {annMae}")
print(f"ANN Root Mean Squared Error: {rootannMse}")
ann.summary()
ann.save('models_dataFiles/ann_model.h5')

# Comparing MSE of all models and selecting the best one
maeScores = {
    'Linear Regression': lrMae,
    # 'Support Vector': svrMae,
    'Decision Tree': dtrMae,
    'Random Forest': rfrMae,
    'ANN': annMse
}
bestModelName = min(maeScores, key=maeScores.get)
print(f"\nThe best model is {bestModelName} with an MSE of {maeScores[bestModelName]}")

# Load test data
print("\nLoading test data...")
testData_url = 'data/test.csv'  # Replace with your test data URL or file path
testData = pd.read_csv(testData_url)

category = {'A':1, 'B':2, 'C':3, 'D':4, 'E':5, 'F':6, 'G':7, 'H':8} 
testData['category'] = testData['category'].map(category)

# Remove rows with 'F' in specific columns
columns_to_check = ['views', 'likes', 'dislikes', 'comment']
for col in columns_to_check:
    testData = testData[testData[col] != 'F']

# Convert these columns to numeric
for col in columns_to_check:
    testData[col] = pd.to_numeric(testData[col], errors='coerce')

# Drop any rows with NaN values that might have been introduced
testData = testData.dropna()

# Encoding features
from sklearn.preprocessing import LabelEncoder
testData['duration'] = LabelEncoder().fit_transform(testData['duration'])
testData['vidid'] = LabelEncoder().fit_transform(testData['vidid'])
testData['published'] = LabelEncoder().fit_transform(testData['published'])

# Normalize the test data using the same scaler fitted on training data
X1 = scaler.transform(testData)

# Load the best model   
if bestModelName == 'ANN':
    best_model = load_model('models_dataFiles/ann_model.h5')
else:
    best_model = joblib.load(f'models_dataFiles/{bestModelName.lower().replace(" ", "_")}_model.pkl')

# Make predictions on the test set
test_pred = best_model.predict(X1)
test_pred = test_pred.flatten()

# Create a DataFrame to save the predictions along with video IDs
output = pd.DataFrame({'vidid': testData['vidid'], 'predicted_adviews': test_pred})

# Save the predictions to a CSV file
output.to_csv('data/predicted_adviews.csv', index=False)
print("Predictions saved to 'predicted_adviews.csv'.")
# print(output)

