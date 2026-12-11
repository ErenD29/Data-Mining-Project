import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import log_loss

trainfile=pd.read_csv('.venv/cmp-4336-project/train.csv', sep=',')
testfile=pd.read_csv('.venv/cmp-4336-project/test.csv')
samplesubmissionfile=pd.read_csv('.venv/cmp-4336-project/sample_submission.csv')

print(trainfile['Status'].value_counts())

trainfile = trainfile[trainfile['Status'].isin(['C', 'CL', 'D'])]
y = trainfile['Status'].map({'C': 0, 'CL': 1, 'D': 2})

column_catg = trainfile.select_dtypes(['object']).columns
categoriencoder = LabelEncoder()

for columns in column_catg:
    if columns != 'Status':
        trainfile[columns] = categoriencoder.fit_transform(trainfile[columns])
        if columns in testfile.columns:
            testfile[columns] = categoriencoder.transform(testfile[columns])

numericalcolumns=trainfile.select_dtypes(include=[np.number]).columns

imputer=SimpleImputer(strategy='median')
trainfile[numericalcolumns]=imputer.fit_transform(trainfile[numericalcolumns])
testfile[numericalcolumns]=imputer.transform(testfile[numericalcolumns])

X=trainfile.drop(columns=['Status','id'])
X_Test=testfile.drop(columns=['id'])

X_Train , X_value, Y_Train , Y_value = train_test_split(X, y, test_size=0.1, random_state=45)

datamodel=GradientBoostingClassifier(n_estimators=300, learning_rate=0.04,max_depth=5, random_state=45,subsample=0.8)
datamodel.fit(X_Train , Y_Train)

yPrediction=datamodel.predict_proba(X_value)
print('logloss: ' ,log_loss(Y_value, yPrediction))

testprediction = datamodel.predict_proba(X_Test)

submission=pd.DataFrame(testprediction, columns=['Status_C', 'Status_CL', 'Status_D'])
submission['id']=testfile['id']
submission=submission[['id', 'Status_C', 'Status_CL', 'Status_D']]
submission.to_csv('submission.csv', index=False)

print('submission file created: submission.csv')



















