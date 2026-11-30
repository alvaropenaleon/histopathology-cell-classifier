#!/usr/bin/env python
# coding: utf-8

# ### Imports

# In[1]:


import sys

from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import train_test_split

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
AUTOTUNE = tf.data.experimental.AUTOTUNE

from sklearn import svm
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from skimage.transform import resize
from skimage.io import imread

import cv2
import random

import os

sys.path.append('../../src')


# In[2]:


dataset_main = pd.read_csv("../data/raw/data_labels_mainData.csv")
dataset_extra = pd.read_csv("../data/raw/data_labels_extraData.csv")


# In[3]:


image_folder = "../data/raw/patch_images"
image_paths = [os.path.join(image_folder, filename) for filename in os.listdir(image_folder)]


# # 3 Image Preprocessing

# ---

# There are many modules that can perform preprocessing for images, when dealing with images, we first check to see if all images shares the same resolution, this is crucial since otherwise features will not match and can potentially crash the program. In this case, we use Keras for importing images for Neural Network use, and cv2 for other models that do not use Keras.

# ### 3.1 For models without using Keras
# ----

# To check if all images share the same width and height:

# In[4]:


resolutions = set()

for i, image_path in enumerate(image_paths):
    im = cv2.imread(image_path)
    resolutions.add(im.shape)
    
print(resolutions)


# Since all images have the same resolution, no rescaling, shifting or rotating operation needs to be done.

# In[5]:


images = []

for img in range(len(dataset_main)):
    img_array=imread(os.path.join(image_folder, str(dataset_main['ImageName'][img])))
    # Convert multi-dimensional array into 1D array
    img_array = img_array.flatten()
    # Convert to float for normalisation
    img_array = img_array.astype(float)
    for i in range(len(img_array)):
        # Normalise
        img_array[i] = img_array[i]/255
    images.append(img_array.flatten())
    

# print(images)


# In[6]:


image_repo = pd.DataFrame(images)
image_repo


# In[7]:


randomlist = []
for i in range(0,20):
    n = random.randint(0,len(images)-1)
    randomlist.append(n)
print('image number chosen:', randomlist)

plt.figure(figsize=(15,4))
for i in range(len(randomlist)):
    plt.subplot(3,10,i+1)
    plt.imshow(images[randomlist[i]].reshape(27, 27, 3),cmap='gray')
    plt.axis('off')
    
plt.show()


# ### 3.2 Image pre-processing with Keras
# ----

# In[8]:


def preprocess_data(image_folder, train_data, val_data, test_data, target_size, batch_size):
    # Get the list of image paths for each set
    train_image_paths = [os.path.join(image_folder, filename) for filename in train_data['ImageName'].values]
    val_image_paths = [os.path.join(image_folder, filename) for filename in val_data['ImageName'].values]
    test_image_paths = [os.path.join(image_folder, filename) for filename in test_data['ImageName'].values]
    
    img_datagen = ImageDataGenerator(rescale=1./255, data_format='channels_last')
    
    train_generator = img_datagen.flow_from_dataframe(
        train_data,
        directory=image_folder,
        x_col='ImageName',
        y_col='isCancerous',
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical'
    )

    val_generator = img_datagen.flow_from_dataframe(
        val_data,
        directory=image_folder,
        x_col='ImageName',
        y_col='isCancerous',
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical'
    )

    test_generator = img_datagen.flow_from_dataframe(
        test_data,
        directory=image_folder,
        x_col='ImageName',
        y_col='isCancerous',
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical'
    )

    # Define the output dictionary
    output = {
        'train_generator': train_generator,
        'val_generator': val_generator,
        'test_generator': test_generator,
        'num_train_samples': len(train_data),
        'num_val_samples': len(val_data),
        'num_test_samples': len(test_data)
    }
    
    return output


# ### 3.3 Dataset splitting
# ----

# In[9]:


def train_test_split_keras(dataset, train_ratio, val_ratio):
    """ 
    Split data into train, val, test that can be used for Keras.
    
    Returns:
    X_train: the training dataset
    X_val: the validation dataset
    X_test: the testing dataset
    """
    test_size = 1 - train_ratio - val_ratio
    val_size = val_ratio/(1 - test_size)
    X_train, X_test = train_test_split(dataset, test_size = test_size, random_state = 1)
    X_train, X_val = train_test_split(X_train, test_size = val_size, random_state = 1)
    return X_train, X_val, X_test

def Dataset_Split(X, y, train_ratio, val_ratio):
    """
    Split into train, val, cross validate which includes train and val, and test.
    
    Param
    X: dataset
    y: target variable
    train_ratio: percentage of data belong to train
    val_ratio: percentage of data belong to validation
    
    Return
    X_train:
    X_val:
    X_trainCV:
    X_test:
    y_train:
    y_val:
    y_trainCV:
    y_test:
    """
    test_size = 1 - train_ratio - val_ratio
    val_size = val_ratio/(1 - test_size)
    X_trainCV, X_test, y_trainCV, y_test= train_test_split(X, y, test_size = test_size, random_state = 1)
    X_train, X_val, y_train, y_val= train_test_split(X_trainCV, y_trainCV, test_size = val_size, random_state = 1)
    
    return X_train, X_val, X_trainCV, X_test, y_train, y_val, y_trainCV, y_test


# # 4. Baseline model with Multi-layer Perceptron
# ----

# In[10]:


def plot_dataset_distributions(train_data, val_data, test_data, class_columns):
    """
    Plot the distributions of the given columns for the three datasets.

    Parameters:
    train_data (DataFrame): the training dataset
    val_data (DataFrame): the validation dataset
    test_data (DataFrame): the testing dataset
    class_columns (list): a list of column names to plot distributions for

    Returns:
    None
    """

    # Set up the subplots
    fig, axs = plt.subplots(len(class_columns), 3, figsize=(15, 5*len(class_columns)))

    # Loop over each class column
    for i, col in enumerate(class_columns):
        # Plot the distribution for the training set
        axs[i][0].hist(train_data[col], bins=10, color='blue')
        axs[i][0].set_title(f"Training Set - {col} Distribution")

        # Plot the distribution for the validation set
        axs[i][1].hist(val_data[col], bins=10, color='green')
        axs[i][1].set_title(f"Validation Set - {col} Distribution")

        # Plot the distribution for the testing set
        axs[i][2].hist(test_data[col], bins=10, color='orange')
        axs[i][2].set_title(f"Testing Set - {col} Distribution")

    # Set the title of the entire plot
    fig.suptitle("Distribution of Dataset Classes for each set.", fontsize=16)

    # Show the plot
    plt.show()


# In[101]:


X_train, X_val, X_test = train_test_split_keras(dataset_main, 0.6, 0.2)


# In[102]:


print("Shape of X_train:", X_train.shape)
print("Shape of X_Val:", X_val.shape)
print("Shape of X_test:", X_test.shape)


# In[104]:


class_columns = ['isCancerous', 'cellType']
plot_dataset_distributions(X_train, X_val, X_test, class_columns)


# In[105]:


X_train['isCancerous'] = X_train['isCancerous'].astype('str')
X_val['isCancerous'] = X_val['isCancerous'].astype('str')
X_test['isCancerous'] = X_test['isCancerous'].astype('str')

preprocessed_data = preprocess_data(
    image_folder=image_folder,
    train_data=X_train,
    val_data=X_val,
    test_data=X_test,
    target_size=(27, 27),
    batch_size=32
)


# In[106]:


input_dim = (27, 27, 3)
hidden_layer_dim = 256
output_classes = 2


# In[107]:


model = tf.keras.Sequential([
    tf.keras.layers.Flatten(input_shape=input_dim),
    tf.keras.layers.Dense(hidden_layer_dim, activation='sigmoid'),
    tf.keras.layers.Dense(output_classes)
])


# In[108]:


model.summary()


# In[109]:


tf.keras.utils.plot_model(model, show_shapes=True)


# In[110]:


model.compile(optimizer='SGD', loss=tf.keras.losses.CategoricalCrossentropy(from_logits=True),
              metrics=['categorical_accuracy'])


# In[115]:


history = model.fit(preprocessed_data['train_generator'], validation_data = preprocessed_data['val_generator'], epochs=50, verbose=2)


# ### 4.1 Evaluation of MLP model
# ----

# In[21]:


def plot_learning_curve(train_loss, val_loss, train_metric, val_metric, metric_name='Accuracy'):
    plt.figure(figsize=(10,5))
    
    plt.subplot(1,2,1)
    plt.plot(train_loss, 'r--')
    plt.plot(val_loss, 'b--')
    plt.xlabel("epochs")
    plt.ylabel("Loss")
    plt.legend(['train', 'val'], loc='upper left')

    plt.subplot(1,2,2)
    plt.plot(train_metric, 'r--')
    plt.plot(val_metric, 'b--')
    plt.xlabel("epochs")
    plt.ylabel(metric_name)
    plt.legend(['train', 'val'], loc='upper left')

    plt.show()


# In[22]:


plot_learning_curve(history.history['loss'], history.history['val_loss'], 
                    history.history['categorical_accuracy'], history.history['val_categorical_accuracy'], 
                    metric_name='Accuracy')


# In[23]:


y_prediction = model.predict(preprocessed_data['val_generator'])
y_prediction = np.argmax (y_prediction, axis = 1)


# In[24]:


y_true = X_val['isCancerous'].to_numpy(dtype="int64")


# In[25]:


result = confusion_matrix(y_true, y_prediction , normalize='pred')
print(result)


# In[26]:


disp = ConfusionMatrixDisplay(confusion_matrix=result, display_labels=[0, 1])
disp.plot()
plt.show()


# # 5 Models
# ----

# ### 5.1 CNN
# ----

# To construct the model:

# In[27]:


def CNN(input_dim, optimizer, metrics):
    model = tf.keras.Sequential()
    model.add(tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_dim))
    model.add(tf.keras.layers.MaxPooling2D((2, 2)))
    model.add(tf.keras.layers.Flatten(input_shape=input_dim))
    model.add(tf.keras.layers.Dense(100, activation='sigmoid'))
    model.add(tf.keras.layers.Dropout(0.5))
    model.add(tf.keras.layers.Dense(2))
    model.compile(optimizer=optimizer, loss=tf.keras.losses.CategoricalCrossentropy(from_logits=True),
              metrics=metrics)
    return model


# In[92]:


input_dim = (27, 27, 3)
optimizer = 'SGD'
metrics = ['categorical_accuracy']

cnn_model = CNN(input_dim, optimizer, metrics)


# In[94]:


history_cnn = cnn_model.fit(preprocessed_data['train_generator'], validation_data = preprocessed_data['val_generator'], epochs=100, verbose=2)


# In[95]:


plot_learning_curve(history_cnn.history['loss'], history_cnn.history['val_loss'], 
                    history_cnn.history['categorical_accuracy'], history_cnn.history['val_categorical_accuracy'], 
                    metric_name='Accuracy')


# Evaluation

# In[113]:


y_prediction = cnn_model.predict(preprocessed_data['val_generator'])
y_prediction = np.argmax (y_prediction, axis = 1)
y_test = X_val['isCancerous'].to_numpy(dtype="int64")
result = confusion_matrix(y_test, y_prediction , normalize='pred')


# In[114]:


disp = ConfusionMatrixDisplay(confusion_matrix=result, display_labels=[0, 1])
disp.plot()
plt.show()


# In[33]:


print(classification_report(y_test, y_prediction))


# ### 5.2 VGG
# ----

# In[34]:


model_VGG_1 = tf.keras.Sequential([
    #VGG block 1
    tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=(27, 27, 3)),
    tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    tf.keras.layers.MaxPooling2D((2, 2)),
    
    #VGG block 2
    tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    tf.keras.layers.MaxPooling2D((2, 2)),
    
    #VGG block 3
    tf.keras.layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
    tf.keras.layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
    tf.keras.layers.MaxPooling2D((2, 2)),
    
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(output_classes),
])


# In[35]:


model_VGG_1.compile(optimizer='SGD',
              loss=tf.keras.losses.CategoricalCrossentropy(from_logits=True),
              metrics=['categorical_accuracy'])


# In[36]:


history_VGG_1 = model_VGG_1.fit(preprocessed_data['train_generator'], 
                                           validation_data=preprocessed_data['val_generator'], 
                                           epochs=25, 
                                           verbose=2)


# In[37]:


plot_learning_curve(history_VGG_1.history['loss'], history_VGG_1.history['val_loss'], 
                    history_VGG_1.history['categorical_accuracy'], history_VGG_1.history['val_categorical_accuracy'], 
                    metric_name='Accuracy')


# In[38]:


y_prediction = model_VGG_1.predict(preprocessed_data['val_generator'])
y_prediction = np.argmax (y_prediction, axis = 1)
y_test = X_val['isCancerous'].to_numpy(dtype="int64")
result = confusion_matrix(y_test, y_prediction , normalize='pred')
disp = ConfusionMatrixDisplay(confusion_matrix=result, display_labels=[0, 1])
disp.plot()
plt.show()


# In[39]:


print(classification_report(y_test, y_prediction))


# ### 5.3 SVM
# ----

# In[40]:


def SVM(**kwargs):
    model = svm.SVC(**kwargs)
    return model


# In[41]:


X_train, X_val, X_trainCV, X_test, y_train, y_val, y_trainCV, y_test = Dataset_Split(image_repo, dataset_main['isCancerous'], 0.6, 0.2)


# In[43]:


X_train


# In[44]:


y_train


# In[45]:


svm_model = SVM()
svm_result = svm_model.fit(X_train, y_train)


# In[46]:


svm_history = svm_result.predict(X_val)


# In[47]:


svm_score = accuracy_score(y_val, svm_history)
svm_score


# In[48]:


svm_result = confusion_matrix(y_val, svm_history , normalize='pred')


# In[49]:


disp = ConfusionMatrixDisplay(confusion_matrix=svm_result, display_labels=[0, 1])
disp.plot()
plt.show()


# In[50]:


print(classification_report(y_val, svm_history))


# ### 5.4 Decision Tree
# ----

# In[51]:


def Decision_Tree(**kwargs):
    model = DecisionTreeClassifier(**kwargs)
    return model


# In[52]:


dt_model = Decision_Tree()

dt_result = dt_model.fit(X_train, y_train)


# In[53]:


dt_history = dt_result.predict(X_val)


# In[54]:


dt_score = accuracy_score(y_val, dt_history)
dt_score


# In[55]:


dt_result = confusion_matrix(y_val, dt_history , normalize='pred')
disp = ConfusionMatrixDisplay(confusion_matrix=dt_result, display_labels=[0, 1])
disp.plot()
plt.show()


# In[56]:


print(classification_report(y_val, dt_history))


# It is theorised that Decision tree will almost always perform worse than Random Forest because Random Forest is designed to resolve issues with overfitting with decision trees by having different instances of trees with random features selected. Therefore, decision tree is a good base model for Random Forest.

# ### 5.5 Random Forest
# ----

# In[57]:


def Random_Forest(**kwargs):
    model = RandomForestClassifier(**kwargs)
    return model


# In[58]:


rf_model = Random_Forest()

rf_result = rf_model.fit(X_train, y_train)


# In[59]:


rf_history = rf_result.predict(X_val)


# In[60]:


rf_score = accuracy_score(y_val, rf_history)
rf_score


# In[61]:


rf_result = confusion_matrix(y_val, rf_history , normalize='pred')
disp = ConfusionMatrixDisplay(confusion_matrix=rf_result, display_labels=[0, 1])
disp.plot()
plt.show()


# In[62]:


print(classification_report(y_val, rf_history))


# # 6 Hyperparameter Tuning

# ### 6.1  Grid Search
# ----

# In[63]:


def Grid_Search(**kwargs):
    model = GridSearchCV(**kwargs)
    return model


# ### 6.2 Using Random Forest for Grid Search

# In[64]:


n_estimators = [int(x) for x in np.linspace(start = 200, stop = 600, num = 3)]
max_depth = [int(x) for x in np.linspace(10, 20, num = 2)]
min_samples_split = [int(x) for x in np.linspace(2, 4, num = 2)]
min_samples_leaf = [1, 2]
bootstrap = [True, False]

all_grid = {'n_estimators': n_estimators,
               'max_depth': max_depth,
               'min_samples_split': min_samples_split,
               'min_samples_leaf': min_samples_leaf,
               'bootstrap': bootstrap}


# In[65]:


rf = Random_Forest()

rf_grid = Grid_Search(estimator = rf, param_grid = all_grid, cv = 4, verbose=2, n_jobs = -1)


# In[66]:


rf_grid.fit(X_trainCV, y_trainCV)


# In[67]:


def getBest_result(model):
    print(model.best_params_)
    print(rf_grid.best_score_)


# In[68]:


getBest_result(rf_grid)


# In[69]:


rf_grid_best = rf_grid.predict(X_test)


# In[70]:


def getResult(y_test, y_pred):
    model_grid_score = accuracy_score(y_test, y_pred)
    print('Model Accuracy', model_grid_score)
    result = confusion_matrix(y_test, y_pred , normalize='pred')
    disp = ConfusionMatrixDisplay(confusion_matrix=result, display_labels=[0, 1])
    disp.plot()
    plt.show()
    return model_grid_score


# In[71]:


getResult(y_test, rf_grid_best)


# In[72]:


print(classification_report(y_test, rf_grid_best))


# ### 6.3 Random Search
# ----

# In[73]:


def Random_Search(**kwargs):
    model = RandomizedSearchCV(**kwargs)
    return model


# ### 6.4 Using SVM for Random Search

# In[76]:


C = [int(x) for x in np.linspace(1, 20, num = 7)]
kernel = ['rbf','poly']

param = {"C": C, "kernel": kernel}

svm_model = SVM()
svm_grid = Random_Search(estimator = svm_model, param_distributions = param, refit='accuracy', n_jobs=-1, cv=4, verbose=0, n_iter = 10)


# In[77]:


svm_history = svm_grid.fit(X_trainCV, y_trainCV)


# In[78]:


getBest_result(svm_grid)


# In[79]:


svm_random_best = svm_grid.predict(X_test)


# In[80]:


getResult(y_test, svm_random_best)


# In[81]:


print(classification_report(y_test, svm_random_best))


# ### 6.5 Random Forest using Randomised Search

# In[86]:


rf_random = Random_Forest()

criterion = ['entropy', 'log_loss']
max_depth = [int(x) for x in np.linspace(10, 30, num = 5)]
min_samples_split = [2, 4, 8]

param = {'criterion': criterion, 'max_depth': max_depth, 'min_samples_split': min_samples_split}

rf_random_model = Random_Search(estimator = rf_random, param_distributions = param, verbose = 2, n_jobs = -1, n_iter = 10)


# In[87]:


rf_history = rf_random_model.fit(X_trainCV, y_trainCV)


# In[88]:


getBest_result(rf_random_model)


# In[89]:


rf_random_best = rf_random_model.predict(X_test)


# In[90]:


getResult(y_test, rf_random_best)


# In[91]:


print(classification_report(y_test, rf_random_best))


# # 7 Observations
# ----

# Based on the results gathered, the result showed non-neural network models performed better than neural network models. Despite having the model ran for 25 or 50 epochs, the performance was mediocre and is not considered safe to deploy this model to real world scenarios. The cause of the poor performance can be contributed to:
# * Poor configuration of layers
# * Poor combination of layers stacking
# * Incorrect sizes of nodes in any layer.
# * Limited time allowance to run the model
# Neural Network is excellent for finding a promising hypothesis at the expense of runtime and resource requirements. The model requires many epochs to improve its model, but then it can produce results better than fast algorithms like Random Forest and Support Vector Machines. However, one of the major challenges of Neural Network is the ability to escape local minima, with stochastic gradient descent, when learning rate is high, it is able to escape the local minima. 
# 
# The CNN model recorded 50% accuracy, basically performed on par with random. This can be caused by any of the 4 reasons mentioned above, but also can be caused by external factors such as improper data processing. 
# 
# The VGG model recorded almost identical performance when compared to CNN.
# 
# Support Vector Machines provided 90% accuracy in its first run, with precision, F1 score and recall all at 92%. This meets the target of the task and looks promising for hyperparameter tuning to gain extra performance with L2 Regularisation set at 1 by default. 
# 
# Decision Tree is fast to implement, but performance is average. It has an accuracy of 76%, recall and F1 score of 79% and precision of 80%. With a false negative rate of 0.2 for all false predictions, this model is still somewhat unreliable in determining whether the patient has cancer or not. 
# 
# Random Forest follows closely behind SVM in terms of performance, it has 88% accuracy with similar percentages for precision and F1 score, it performed 93% on recall, which is the highest observed. Unfortunately, despite Grid Search being conducted, no improvements were made.
# 
# 
# 
# In terms of providing the ultimate judgment for real life application, the first aspect to consider which model is best to use is the amount of new data collected within a period of time before adding new data and retrain the model. If new data is being feeded faster than the algorithm, then choosing a fast running model while sacrificing minimum percentage of accuracy would be preferred to handle large amounts of incoming data. In real life scenarios, morphological characteristics are also taken into consideration when analysing images, therefore, fast algorithm runtime isn't the most desired trait. 
# 
# From the current results, SVM and Random Forest are the algorithms recommended when tuning is minimal, however, when the complexity of tuning is unlimited and time is not a concern, Neural Networks will return better results.
# 
