import pandas as pd #library to read csv files (file format the data is stored)
import tensorflow as tf #machine learning library that helps us make neural networks by providing already made loss and optimizer functions
import numpy as np #library that allows us to do operations with multi-dimensional arrays quickly
import matplotlib.pyplot as plt #library for visualising data

DATA_DIR = r"C:\Users\hjgou\OneDrive\Desktop\Programming\Python\data science\data\diabetes\diabetes_prediction_dataset.csv"

df = pd.read_csv(DATA_DIR) #reading the csv into a variable

df = df.drop('smoking_history', axis='columns')
#this column is vague, with class names like 'ever', 'former', 'not current'
#we drop it since the data is vague and will not help with training the model

for i in range(len(df["gender"])):
    if df["gender"][i] == "Female":
        df["gender"][i] = 0
    else:
        df["gender"][i] = 1        
#changing sex data into binary form so computer can understand it

features = df.drop(["diabetes"], axis=1)
labels = df["diabetes"]
#we seperate the dependent variable from our indepent variables

features = features.values.tolist()
labels = labels.values.tolist()
#This is a large dataset with lots of independent variables
#which is why I opted for a neural network, since they are good
#at making abstractions with lots of variables and are effecient with large
#datasets, instead of other machine-learning algorithms like k-nearest neighbour


trainX = []
trainy = []
testX = []
testy = []

for i in range(len(features)):
    if i % 5 == 0: #every 5 entries will be entered into the test set, for an 80/20 split
        testX.append(features[i])
        testy.append(labels[i])
    else:
        trainX.append(features[i])
        trainy.append(labels[i])
#splitting data into sets for training and testing

trainX, trainy, testX, testy = np.array(trainX), np.array(trainy), np.array(testX), np.array(testy)

model = tf.keras.models.Sequential([
    tf.keras.layers.Dense(7, activation='relu'),
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])
#this is the model
#layer 1 is our input layer, it has 7 neurons to accomodate our 7 independent variables
#layer 2 is our hidden layer, which performs matrix multiplication to perform abstractions and recognise patterns in the dataset
#layer 3 is our output layer, which has just one neuron because our output will be one number between 0 (no diabetes) and 1 (has diabetes)
#the relu activation function eliminates negative results, i use it because our end result must be a positive number
#the sigmoid function forces our result between 0 and 1

model.compile(optimizer='adam',
              loss=tf.keras.losses.BinaryCrossentropy(), 
              metrics=['accuracy'])
#the adam optimizer tweaks the neural network by changing the weights
#we use the binary crossentropy loss function since the correct answer is either 0 or 1

history = model.fit(trainX, trainy, epochs=100, batch_size=1000, validation_split=0.2)

predictions = model.predict(testX)

print(predictions)

accurate = 0

for i in range(len(predictions)):
    if round(float(predictions[i])) == testy[i]:
        accurate += 1
        
print(f"Accuracy on test data is {accurate / len(testy) * 100}%")

plt.plot(history.history['loss']) 
plt.plot(history.history['val_loss'])
plt.show() #this is how frequently our model got it wrong over the training process

plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.show() #this is our model's accuracy over the training process
