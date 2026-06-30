import pandas as pd

df = pd.read_csv('train.csv')
print(df.head())
print(df.info())

df = df.drop(['Cabin','Name','Ticket','PassengerId'],axis = 1)

df['Age'] = df['Age'].fillna(df['Age'].median())

df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

print(df.isnull().sum())

df['Sex'] = df['Sex'].map({'male':0 , 'female':1})
df = pd.get_dummies(df , columns=['Embarked'],drop_first=True)
print(df.head())

from sklearn.model_selection import train_test_split

x = df.drop('Survived' , axis= 1)
y = df['Survived']

x_train, x_test,y_train, y_test = train_test_split(x ,y ,test_size= 0.2 , random_state= 42 )

print(x_train.shape)
print(y_test.shape)

from sklearn.linear_model import LogisticRegression  

model = LogisticRegression(max_iter = 1000)
model.fit(x_train,y_train)

predictions = model.predict(x_test)

print(predictions)

from sklearn.metrics import accuracy_score , confusion_matrix , classification_report

print("accuracy_score :", accuracy_score(y_test , predictions) )
print("confusion_matrix:\n",confusion_matrix(y_test,predictions))
print("classification_report :\n",classification_report(y_test,predictions))


from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(x_train , y_train)

rf_predictions =rf_model.predict(x_test)
print("Random Forest Accuracy :", accuracy_score(y_test , rf_predictions))