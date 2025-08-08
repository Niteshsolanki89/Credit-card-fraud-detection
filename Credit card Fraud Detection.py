import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# load the dataset to a pandas dataframe
credit_card_data = pd.read_csv("creditcard.csv")
# print top 5 rows of data
credit_card_data.head()
# print("creditcard data =" , credit_card_data)
# print 5 last rows of data
credit_card_data.tail()
# finding the info of dataset , it shows us that is there any null value in the colomn or rows or have any missing value in it
credit_card_data.info()
# another way to find missing value in dataset
credit_card_data.isnull().sum()
# distribution of legit transactions and fraudulent transactions
credit_card_data['Class'].value_counts()
# Know this data in is highly unbalanced form we balanced it
# 0 represents Normal Transactions 
# 1 represents Fraudulent Transaction
# Know seperating the data for analysis
legit = credit_card_data[credit_card_data.Class == 0]
fraud = credit_card_data[credit_card_data.Class == 1]
print(legit.shape)
print(fraud.shape)
#statistical measure of data
legit.Amount.describe()
fraud.Amount.describe()
# Comparing the values of both transactions
credit_card_data.groupby('Class').mean()
# build a sample dataset containing similar distribution of normal and fraud transaction
#  no. of fraud transaction -- 492
legit_sample = legit.sample(n=492)
# add two dataframes
new_data = pd.concat([legit_sample , fraud], axis =0)
new_data.head()
new_data.tail()
new_data['Class'].value_counts()
new_data.groupby('Class').mean()
x = new_data.drop(columns = 'Class' , axis =1)
y = new_data['Class']
print(x)
print(y)
x_train , x_test , y_train , y_test = train_test_split(x ,y ,test_size =0.2 ,stratify = y ,random_state =2)
print(x.shape, x_train.shape, x_test.shape)
model = LogisticRegression()
# training the Logistic Regression Model with Training Data
model.fit(x_train, y_train)
# accuracy on training data
x_train_prediction = model.predict(x_train)
training_data_accuracy = accuracy_score(x_train_prediction, y_train)
print('Accuracy on Training data : ', training_data_accuracy)
# accuracy on test data
x_test_prediction = model.predict(x_test)
test_data_accuracy = accuracy_score(x_test_prediction, y_test)
print('Accuracy score on Test Data : ', test_data_accuracy)