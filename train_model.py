import pandas as pd
import joblib #saving and loading the model
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report,confusion_matrix,accuracy_score

#load dataset
df=pd.read_csv("creditcard.csv")

print("Dataset loaded successfully")
print("Data Shape:",df.shape)


X=df.drop("Class",axis=1) # dividing features(x) and labels(y) ,axis=1(column) axis=0(row)
y=df["Class"] #labels
"""x=x.select_dtypes(include=["])"""

#Scaling
scaler=StandardScaler() #used for min-max scaling and z-score
X_scaled=scaler.fit_transform(X)

#Spilt 
X_train,X_test,y_train,y_test=train_test_split(
    X_scaled,y, #feature dataset ranges in between 0's and 1's
    test_size=0.2,# 20%  of dataset used for testing data
    random_state=42, #state which defines randomness of dataset
    stratify=y #ratio of training and testing must be equal and common 
)

#Train
model=LogisticRegression(class_weight="balanced",max_iter=5000)
model.fit(X_train,y_train)

print("\nModel Trained Successfully")

#Evaluate

y_pred=model.predict(X_test)

print("\nAccuracy:",accuracy_score(y_test,y_pred))
print("\nClassification Report:",classification_report(y_test,y_pred))
print("\nConfusion Matrix:\n",confusion_matrix(y_test,y_pred))

#save Model

joblib.dump(model,"fraud_model.pkl")
joblib.dump(scaler,"scaler.pkl") #  weigthts ---(w1,w2,w3)pkl files is for storing data


print("\n model and Scaler Saved successfully ")