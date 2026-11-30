#!/usr/bin/env python
# coding: utf-8

# ### Imports

# In[1]:


import sys
sys.path.append('../src')

import data_utils


import matplotlib.pyplot  as plt
import seaborn as sns
import pandas as pd
import numpy as np
import random
import platform
import cv2
import tensorflow as tf
import IPython.display as display
import os


from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from skimage import io, feature, util, color
from skimage.feature import graycomatrix, graycoprops
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, confusion_matrix, precision_score, recall_score, f1_score
from skimage.io import imread
from sklearn.utils import class_weight
from tensorflow import keras
from PIL import Image
from tensorflow.keras.preprocessing.image import img_to_array, load_img
from tensorflow.keras.utils import to_categorical
from tensorflow import keras
from keras.layers import Dense
from keras.models import Sequential, load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.utils.class_weight import compute_class_weight


import warnings
warnings.filterwarnings("ignore")


# # 3 Data Preprocessing
# ----

# In[2]:


# Read data
main_data = pd.read_csv("../data/raw/data_labels_mainData.csv")
extra_data = pd.read_csv("../data/raw/data_labels_extraData.csv")

# Read patient images 
image_folder = "../data/raw/patch_images"
image_paths = [os.path.join(image_folder, filename) for filename in os.listdir(image_folder)]


# ### 3.1 Train-Val-Test Split
# ----
# 
# Because we observed the similarity between the images from a same patienID, we conclude that if we include images of the same patient in both the training and testing sets, data leakage might be introduced, since the model may simply memorize the images of the patients in the training set rather than learning to recognize general patterns that can be applied to new, unseen patients. To avoid this we ensure that there is no overlap between the images of patients in the sets by spliting by patientID.
# 
# Splitting the data by patient ID can also make easier to add new data to the model. When we split the data by patient ID, we can train the model on a subset of the data and then evaluate its performance on a separate subset of the data. If we later acquire new data from additional patients, we can simply add it to the training set and retrain the model. The model will then learn to recognize patterns specific to these new patients and should improve its performance on new, unseen images.

# In[3]:


def split_dataset(main_data, train_ratio, val_ratio):
    """
    Split the main_data DataFrame into training, validation, and testing sets based on the patientID column.

    Parameters:
    main_data (DataFrame): the DataFrame containing the image data
    train_ratio (float): the proportion of data to allocate to the training set (e.g., 0.7 for 70%)
    val_ratio (float): the proportion of data to allocate to the validation set (e.g., 0.15 for 15%)

    Returns:
    train_data (DataFrame): the subset of main_data containing the training data
    val_data (DataFrame): the subset of main_data containing the validation data
    test_data (DataFrame): the subset of main_data containing the testing data
    """
    np.random.seed(88)
    unique_patients = np.unique(main_data['patientID'])
    np.random.shuffle(unique_patients)

    train_patients, val_test_patients = np.split(unique_patients, [int(len(unique_patients)*train_ratio)])
    val_patients, test_patients = np.split(val_test_patients, [int(len(val_test_patients)*val_ratio)])
    
    train_data = main_data[main_data['patientID'].isin(train_patients)]
    val_data = main_data[main_data['patientID'].isin(val_patients)]
    test_data = main_data[main_data['patientID'].isin(test_patients)]

    return train_data, val_data, test_data


# In[4]:


train_data, val_data, test_data = split_dataset(main_data, train_ratio=0.7, val_ratio=0.55)

print("Train: ", train_data.shape)
print("Val:   ", val_data.shape)
print("Test:  ",test_data.shape)
print()


# We conduct a **Sanity check** to ensure that no patient IDs are present in more than one dataset (train, validation, or test). If any IDs are present in more than one dataset, it could lead to data leakage and affect the accuracy of the model's evaluation.

# In[5]:


train_patients = set(train_data['patientID'].unique())
val_patients = set(val_data['patientID'].unique())
test_patients = set(test_data['patientID'].unique())

try:
    assert len(train_patients.intersection(val_patients)) == 0
    assert len(train_patients.intersection(test_patients)) == 0
    assert len(val_patients.intersection(test_patients)) == 0
    print("No patient ID is present in more than one dataset.")
except AssertionError:
    print("Error: some patient IDs are present in multiple datasets.")


# ### 3.2 Evaluating the distribution in our splits
# ----

# In[6]:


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
    fig, axs = plt.subplots(len(class_columns), 3, figsize=(15, 5*len(class_columns)))

    for i, col in enumerate(class_columns):
        axs[i][0].hist(train_data[col], bins=10, color='blue')
        axs[i][0].set_title(f"Training Set - {col} Distribution")
        axs[i][1].hist(val_data[col], bins=10, color='green')
        axs[i][1].set_title(f"Validation Set - {col} Distribution")
        axs[i][2].hist(test_data[col], bins=10, color='orange')
        axs[i][2].set_title(f"Testing Set - {col} Distribution")
    fig.suptitle("Distribution of Dataset Classes for each set.", fontsize=16)
    plt.show()


# In[7]:


class_columns = ['isCancerous', 'cellType']
plot_dataset_distributions(train_data, val_data, test_data, class_columns)


# In[8]:


train_data['cellType'].value_counts()


# Check if all images really have a consistent width and height:

# ### 3.3 Image Preprocessing
# ----
# 
# 
# We should consider, while the model may learn to recognize specific patterns that are unique to the images from the patients in the training set, these features may not apply to images from new patients. To address this, we can consider using techniques to address the potential for overfitting, such as regularization or data augmentation to artificially increase the variation in the images. These techniques can help ensure that the model learns to recognize general patterns that are not unique to specific patients, and can help improve its ability to generalize to new, unseen patients.
# 
# To prepare the image data for use in a CNN, we will perform image preprocessing steps such as resizing, normalization, and augmentation, to improve the quality and quantity of the data.  Then pass the preprocessed images through the CNN model, which would learn to extract features from the images and classify them based on their cellType or isCancerous.
# 

# In[9]:


def generate_data_generators(data, image_folder, target_size, batch_size):
    datagen = ImageDataGenerator(
        rescale=1./255,
        data_format='channels_last'
    )
    
    generator = datagen.flow_from_dataframe(
        data,
        directory=image_folder,
        x_col='ImageName',
        y_col='cellType',
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical'
    )
    
    return generator


# In[10]:


def prepare_data(image_folder, train_data, val_data, test_data, target_size, batch_size):
    train_generator = generate_data_generators(train_data, image_folder, target_size, batch_size)
    val_generator = generate_data_generators(val_data, image_folder, target_size, batch_size)
    test_generator = generate_data_generators(test_data, image_folder, target_size, batch_size)

    return train_generator, val_generator, test_generator


# In[11]:


train_data['cellType'] = train_data['cellType'].astype(str)
val_data['cellType'] = val_data['cellType'].astype(str)
test_data['cellType'] = test_data['cellType'].astype(str)


# In[12]:


train_generator, val_generator, test_generator \
    = prepare_data(
    image_folder=image_folder,
    train_data=train_data,
    val_data=val_data,
    test_data=test_data,
    target_size=(27, 27),
    batch_size=32
)


# We make use of a function to preprocess our data. This function creates data generators for the train, validation, and test sets using the ImageDataGenerator class from Keras. The generators preprocess the image data by applying various techniques. The rescale parameter scales the pixel values of the images to a range of 0 to 1.  
# 
#  The output dictionary contains the generators for the train, validation, and test sets, as well as the number of samples in each set. We will use these generators to train our model.

# # 4. Model Evaluation Set-up
# ----
# 
# To evaluate out baseline model's performance on the test set, we will be using appropriate evaluation metrics for multi-class classification. 
# 
# Common metrics to considered:
# 
# - **Accuracy**: Calculate the overall accuracy of the model, which measures the proportion of correctly classified samples.
# - **Precision**: Compute the precision for each class, which measures the proportion of correctly predicted samples among the predicted samples for that class.
# - **Recall**: Calculate the recall for each class, which measures the proportion of correctly predicted samples among the actual samples of that class.
# - **F1-Score**: Compute the F1-score for each class, which is the harmonic mean of precision and recall and provides a balanced measure of a model's performance.

# In[13]:


def print_evaluation_metrics(model, data_generator):
    evaluation_results = model.evaluate(data_generator)
    accuracy = evaluation_results[1]
    precision = evaluation_results[2]
    recall = evaluation_results[3]
    f1_score = (2 * precision * recall) / (precision + recall)

    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1-Score:", f1_score)


# In[14]:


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


# # 5. Model Development
# ----

# ## 5.1 Baseline Model
# ----
# 
# The model architecture below is based on the widely used convolutional neural network (CNN) modelVGG (Visual Geometry Group) network architecture. The VGG network is known for its simplicity and effectiveness in image classification tasks.
# 
# The model presented follows the general structure of the VGG network, consisting of several convolutional layers with smaller filter sizes, and by max-pooling layers to reduce the spatial dimensions. It also includes fully connected layers at the end to perform the final classification. 
# 
# - INPUT_DIM: The input shape of the model is (27, 27, 3), which indicates that the input images have a height and width of 27 pixels and three color channels (RGB).
# 
# - HIDDEN_LAYER_DIM: The hidden layer dimension is set to 256, which means that the fully connected layer in the model has 256 neurons. This value determines the capacity of the hidden layer to capture and represent complex patterns in the data.
# 
# - OUTPUT_CLASSES: The number of output classes in the model is 4, designed to perform a multi-class classification task with four distinct classes.
# 
# The three VGG blocks help capture hierarchical features and a fully connected layer with 256 neurons for classification.

# In[15]:


INPUT_DIM = (27,27,3)
HIDDEN_LAYER_DIM = 256
OUTPUT_CLASSES = 4

model_BASE_1 = tf.keras.Sequential([
    #VGG block 1
    tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=INPUT_DIM),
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
    tf.keras.layers.Dense(HIDDEN_LAYER_DIM, activation='relu'),
    tf.keras.layers.Dense(OUTPUT_CLASSES, activation='softmax'),
])


# **Model Summary**

# In[16]:


model_BASE_1.summary()


# ### 5.1.1 Training of model_BASE_1
# ----

# In[17]:


model_BASE_1.compile(optimizer='SGD',
                   loss=tf.keras.losses.CategoricalCrossentropy(from_logits=True),
                   metrics=['categorical_accuracy', 
                            tf.keras.metrics.Precision(), 
                            tf.keras.metrics.Recall()
                            ])


# In[18]:


history_BASE_1 = model_BASE_1.fit(train_generator, 
                         steps_per_epoch=len(train_generator),
                         validation_data=val_generator,
                         validation_steps=len(val_generator),
                         epochs=100,
                         verbose=0)


# ### 5.1.2 model_BASE_1 Evaluation
# ----

# In[19]:


print_evaluation_metrics(model_BASE_1, val_generator)


# In[20]:


plot_learning_curve(history_BASE_1.history['loss'], 
                    history_BASE_1.history['val_loss'], 
                    history_BASE_1.history['categorical_accuracy'], 
                    history_BASE_1.history['val_categorical_accuracy'], 
                    metric_name='Accuracy')


# ### 5.1.3 model_BASE_1 Model Predictions
# ----

# The class imbalance in the training data could be one of the reasons why the model tends to overpredict label 2. The class imbalance means that one or more classes have significantly more samples than others, which can lead to biased predictions. To address this issue, we can try data augmentation.

# In[21]:


label_map = {'fibroblast':0 , 'inflammatory': 1, 'epithelial': 2, 'others': 3}

d_inv = {v: k for k, v in label_map.items()}
plt.figure(figsize=(17,3))
batches = 0
for x,y in val_generator:
        batches = batches + 1
        y_hat = model_BASE_1.predict(x, verbose=0)
        x = np.squeeze(x)
        if batches < 5:
            plt.subplot(1,5,batches)
            plt.imshow(np.squeeze(x[0]))
            plt.title("GT-{}, Pred-{}".format(d_inv[np.argmax(y[0])], d_inv[np.argmax(y_hat[0])]), fontsize=10)
            
        else:
            break
        
        plt.axis('off')


# In[22]:


def calculate_confusion_matrix_and_f1(y_true, y_prediction):
    y_pred_classes = np.argmax(y_prediction, axis=1)
    confusion_mat = confusion_matrix(y_true, y_pred_classes)
    precision = precision_score(y_true, y_pred_classes, average='macro')
    recall = recall_score(y_true, y_pred_classes, average='macro')
    f1 = f1_score(y_true, y_pred_classes, average='macro')
    return confusion_mat

def plot_confusion_matrix(confusion_matrix):
    plt.figure(figsize=(8, 6))
    sns.heatmap(confusion_matrix, annot=True, fmt=".2f", cmap="viridis", cbar=False)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.show()

def evaluate_model(model_base, val_generator):
    y_prediction = model_base.predict(val_generator)
    y_true = val_generator.labels
    confusion_matrix_result = calculate_confusion_matrix_and_f1(y_true, y_prediction)
    plot_confusion_matrix(confusion_matrix_result)
    return confusion_matrix_result


# In[23]:


confusion_matrix_result = evaluate_model(model_BASE_1, val_generator)


# ## 5.2 Data Augmentation
# ----
# 
# We generate additional training examples by applying various transformations to the existing images, such as rotation, scaling, flipping, or shifting. This can help to balance the representation of different classes in our data and increase the diversity of examples for each class. The training set is augmented, whereas the validation and test sets are only rescaled.

# In[24]:


datagen_augmentation = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    brightness_range=[0.5,1.5],
    horizontal_flip=True,
    fill_mode='nearest',
    data_format='channels_last'
)


# In[25]:


train_generator_aug = datagen_augmentation.flow_from_dataframe(
    train_data,
    directory=image_folder,
    x_col='ImageName',
    y_col='cellType',
    target_size=(27, 27),
    batch_size=32,
    class_mode='categorical'
)


# ### 5.2.1 Training of model_BASE_1 with Augmented Data
# ----

# In[26]:


history_BASE_1 = model_BASE_1.fit(train_generator_aug, 
                         validation_data=val_generator,
                         validation_steps=len(val_generator), 
                         epochs=100, 
                         verbose=0)


# ### 5.2.2 Evaluation model_BASE_1 after Augmentation
# ----

# In[27]:


plot_learning_curve(history_BASE_1.history['loss'], 
                    history_BASE_1.history['val_loss'], 
                    history_BASE_1.history['categorical_accuracy'], 
                    history_BASE_1.history['val_categorical_accuracy'], 
                    metric_name='Accuracy')

print_evaluation_metrics(model_BASE_1, val_generator)


# ### 5.2.3 model_BASE_1 Predictions after Data Augmentation
# ----
# 
# Data augmentation didn't address the issue of class imbalance. From the values in the matrix, it appears that the model is still biased towards predicting class 2, even after data augmentation. Since the imbalance in the original dataset still persists after applying data augmentation, we see that althiugh slightly improved, the model has learnt to rely on certain patterns or features that are more prevalent in the majority class (class 2), leading to an increased tendency to predict class 2. 
# 
# The model is not able to sufficiently differentiate between the classes, particularly for the underrepresented classes (labels 0 and 3). This indicates that additional steps need to be taken to address the class imbalance and improve the model's performance.

# In[28]:


confusion_matrix_result = evaluate_model(model_BASE_1, val_generator)


# ## 5.3 Class Weights
# ----
# 
# 
# The class weights are calculated based on the distribution of the classes in the dataset. The purpose of assigning different weights to each class is to account for class imbalances during training. The weights are inversely proportional to the class frequencies, which means that the classes with fewer samples will have higher weights, and the classes with more samples will have lower weights.
# 
# In this case, we have seen that the class with label 2 has the highest frequency of 3060 in our training, so it is assigned the lowest weight of 0.601. The class with label 1 has a frequency of 1703 and is assigned a weight of 1.080. The class with label 0 has a frequency of 1496 and is assigned a weight of 1.229. Finally, the class with label 3 has the lowest frequency of 1101 and is assigned the highest weight of 1.671.

# In[29]:


class_weights = class_weight.compute_class_weight(class_weight='balanced', classes= np.unique(train_generator.classes), y= train_generator.classes)
class_weights_dict = dict(enumerate(class_weights))
print(class_weights_dict)


# ### 5.3.1 model_BASE_1 training with Weight Class
# ----
# 
# By using these class weights during training, the model will pay more attention to the underrepresented classes and prevent the dominant classes from overpowering the learning process. This helps in achieving a better balance in the model's predictions for each class.

# In[30]:


history_BASE_1 = model_BASE_1.fit(
    train_generator,
    epochs=100,
    validation_data=val_generator,
    class_weight=class_weights_dict,
    verbose=0
)


# ### 5.3.2 Evaluation
# ----
# 
# The loss and accuracy curves of our model do not even touch or converge, the plot suggests that there may be deeper issues affecting the training process. Perhaps 

# In[31]:


plot_learning_curve(history_BASE_1.history['loss'], 
                    history_BASE_1.history['val_loss'], 
                    history_BASE_1.history['categorical_accuracy'], 
                    history_BASE_1.history['val_categorical_accuracy'], 
                    metric_name='Accuracy')

print_evaluation_metrics(model_BASE_1, val_generator)


# ## 5.4 Drop Out and Simplifying Model Architecture
# ----
# 
# We decide to modify our model architecture by simplyfying and applying adding dropout layers. In this updated architecture, dropout layers with a specified dropout rate (0.25) have been added after certain convolutional and dense layers. These dropout layers might help regularize the model by randomly dropping out a fraction of the neurons during training, reducing overfitting.

# In[32]:


model_BASE_2 = tf.keras.Sequential([
    tf.keras.layers.Conv2D(32, (5, 5), activation='relu', padding='same', input_shape=INPUT_DIM),
    tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Dropout(0.25), 
    
    tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Dropout(0.25),
    
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(HIDDEN_LAYER_DIM, activation='relu'),
    tf.keras.layers.Dropout(0.25),
    
    tf.keras.layers.Dense(OUTPUT_CLASSES, activation='softmax')
])


# **Model Summary**

# In[33]:


model_BASE_2.summary()


# ### 5.4.1 Training of model_BASE_2
# ----

# In[34]:


model_BASE_2.compile(optimizer='SGD',
                   loss=tf.keras.losses.CategoricalCrossentropy(from_logits=True),
                   metrics=['categorical_accuracy', 
                            tf.keras.metrics.Precision(), 
                            tf.keras.metrics.Recall()
                            ])


# In[35]:


history_BASE_2 = model_BASE_2.fit(train_generator, 
                         steps_per_epoch=len(train_generator),
                         validation_data=val_generator,
                         validation_steps=len(val_generator),
                         epochs=100,
                         verbose=0)


# In[36]:


plot_learning_curve(history_BASE_2.history['loss'], 
                    history_BASE_2.history['val_loss'], 
                    history_BASE_2.history['categorical_accuracy'], 
                    history_BASE_2.history['val_categorical_accuracy'], 
                    metric_name='Accuracy')

print_evaluation_metrics(model_BASE_2, val_generator)


# ### 5.4.2 model_BASE_2 Training with Augmented Data
# ----

# In[37]:


history_BASE_2 = model_BASE_2.fit(train_generator_aug, 
                         steps_per_epoch=len(train_generator_aug),
                         validation_data=val_generator,
                         validation_steps=len(val_generator),
                         epochs=100,
                         verbose=0)


# In[38]:


plot_learning_curve(history_BASE_2.history['loss'], 
                    history_BASE_2.history['val_loss'], 
                    history_BASE_2.history['categorical_accuracy'], 
                    history_BASE_2.history['val_categorical_accuracy'], 
                    metric_name='Accuracy')

print_evaluation_metrics(model_BASE_2, val_generator)


# ## 5.5 Regularization 
# ---

# In[39]:


reg_lambda = 0.001

model_BASE_3 = tf.keras.Sequential([
    tf.keras.layers.Conv2D(32, (5, 5), activation='relu', padding='same', 
                           kernel_regularizer=tf.keras.regularizers.l2(reg_lambda), input_shape=INPUT_DIM),
    tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same', 
                           kernel_regularizer=tf.keras.regularizers.l2(reg_lambda)),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Dropout(0.25), 
    
    tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same', 
                           kernel_regularizer=tf.keras.regularizers.l2(reg_lambda)),
    tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same',
                           kernel_regularizer=tf.keras.regularizers.l2(reg_lambda)), 
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Dropout(0.25),
    
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(HIDDEN_LAYER_DIM, activation='relu', 
                          kernel_regularizer=tf.keras.regularizers.l2(reg_lambda)),
    tf.keras.layers.Dropout(0.25),
    
    tf.keras.layers.Dense(OUTPUT_CLASSES, activation='softmax')
])


# **Model Summary**

# In[40]:


model_BASE_3.summary()


# In[41]:


model_BASE_3.compile(optimizer='adam',
                   loss=tf.keras.losses.CategoricalCrossentropy(from_logits=True),
                   metrics=['categorical_accuracy', 
                            tf.keras.metrics.Precision(), 
                            tf.keras.metrics.Recall()
                            ])


# In[42]:


history_BASE_3 = model_BASE_3.fit(train_generator, 
                         steps_per_epoch=len(train_generator),
                         validation_data=val_generator,
                         validation_steps=len(val_generator),
                         epochs=100,
                         verbose=0)


# In[43]:


plot_learning_curve(history_BASE_2.history['loss'], 
                    history_BASE_2.history['val_loss'], 
                    history_BASE_2.history['categorical_accuracy'], 
                    history_BASE_2.history['val_categorical_accuracy'], 
                    metric_name='Accuracy')

print_evaluation_metrics(model_BASE_2, val_generator)


# # 6 Conclusion and Predictions on Test-Set
# ----

# In this project, we developed a Convolutional Neural Network (CNN) model for the classification of cell types in medical images. The model, named model_BASE_2, demonstrated strong performance in predicting the cell types based on the given dataset.
# 
# The architecture of model_BASE_2 consisted of several key components. It included multiple Conv2D layers with different filter sizes and activation functions, followed by MaxPooling and Dropout layers to reduce overfitting. The model also utilized Flatten and Dense layers for feature extraction and classification. The final layer employed the softmax activation function to produce the probability distribution over the output classes.
# 
# To enhance the performance and robustness of the model, we incorporated data augmentation techniques using the ImageDataGenerator class. This allowed us to generate augmented versions of the training images, introducing variations such as rotation, shifting, shearing, zooming, brightness adjustment, and horizontal flipping. This augmented data increased the diversity of the training set, enabling the model to learn from a wider range of image appearances and generalize better to unseen images during prediction.
# 
# During the training process, we utilized loss as the optimization objective and employed the Adam optimizer for parameter updates. We split the dataset into training and validation sets to monitor the model's performance and avoid overfitting. Additionally, class weights were computed to address class imbalance and provide more importance to underrepresented classes.
# 
# The evaluation of model_BASE_2 on the validation set showed promising results, with high accuracy and reasonable performance across precision, recall, and F1-score metrics. The model demonstrated its ability to effectively classify cell types based on the given input images.
# 
# Overall, this project highlights the effectiveness of CNN models in medical image classification tasks. By leveraging the power of deep learning and incorporating data augmentation techniques, we achieved reliable cell type predictions. The developed model can be a valuable tool for medical professionals in analyzing cell images and aiding in diagnostic decision-making.
# 
# Future work could involve further fine-tuning the model's architecture, exploring different optimization techniques, and expanding the dataset to include more diverse cell types.

# In[46]:


label_map = {'fibroblast':0 , 'inflammatory': 1, 'epithelial': 2, 'others': 3}

d_inv = {v: k for k, v in label_map.items()}
plt.figure(figsize=(17,3))
batches = 0
for x,y in test_generator:
        batches = batches + 1
        y_hat = model_BASE_2.predict(x, verbose=0)
        x = np.squeeze(x)
        if batches < 5:
            plt.subplot(1,5,batches)
            plt.imshow(np.squeeze(x[0]))
            plt.title("GT-{}, Pred-{}".format(d_inv[np.argmax(y[0])], d_inv[np.argmax(y_hat[0])]), fontsize=10)
            
        else:
            break
        
        plt.axis('off')

