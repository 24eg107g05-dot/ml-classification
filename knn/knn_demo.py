import numpy as np 
import pandas as pd 
from sklearn.neighbors import KNeighborsClassifier
# sklearn is package, KNeighborsClassifier is class
from sklearn.model_selection import train_test_split
# train_test_split it is used to divide given dataset as four folders for validation
from sklearn.metrics import accuracy_score,confusion_matrix, classification_report
# to convert infinite continuous into scaling below method is used
from sklearn.preprocessing import StandardScaler
# converts continuous data into 
data = pd.read_csv("/home/workspace/my-project/knn/student_results_KNN (1).csv")
print(data.head())
x=data[["hours_studied","attendance"]]
y=data["result"]
print(y.head())
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2)
#print(x_train.shape)
#print(x_test.shape)
#print(y_train.shape)
#print(y_test.shape)
scaler=StandardScaler()
x_train_scaled=scaler.fit_transform(x_train)
print(x_train_scaled)
x_test_scaled=scaler.fit_transform(x_test)
print(x_test_scaled)
model = KNeighborsClassifier()
model.fit(x_train_scaled,y_train)
print("knn trained successfully")
y_pred=model.predict(x_test_scaled)
cm=confusion_matrix(y_test,y_pred)
print("confusion_matrix",cm)
print("metrics report")
print("classification_report",classification_report(y_test,y_pred))