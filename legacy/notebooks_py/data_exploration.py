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

from skimage import io, feature, util, color
from skimage.feature import graycomatrix, graycoprops
from sklearn.model_selection import train_test_split
from tensorflow import keras
from PIL import Image
from imblearn.over_sampling import SMOTE
from tensorflow import keras
from keras.layers import Dense
from keras.models import Sequential, load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator


AUTOTUNE = tf.data.experimental.AUTOTUNE

print(platform.platform())
print(f"Tensorflow: {tf.__version__}")
print(f"Keras: {keras.__version__}")
tf.config.list_physical_devices('GPU')


# # Problem Statement
# ----
# 
# ### Tasks
# ----
# 
# Histopathology is a crucial aspect of cancer diagnosis and treatment. The identification and classification of cancerous cells is a complex task that requires medical expertise. However, with the advent of machine learning, it is now possible to develop systems that can assist medical professionals in this process. Our task is to develop a machine learning system that can classify histopathology images of cancerous cells. 
# 
# To accomplish these tasks, we will be using a modified version of the “CRCHistoPhenotypes” dataset. This dataset consists of 27x27 RGB images of cells from 99 different patients. Our goal is to build a system that can classify images according to whether the given cell image represents cancerous cells or not (isCancerous) and classify images according to cell-type, such as fibroblast, inflammatory, epithelial, or others.
# 
# ### Approach
# ----
# 
# To achieve this, we will be investigating supervised machine learning algorithms for the two tasks. We will build at least one model capable of predicting isCancerous, and at least one model capable of classifying the cell-type. We will also explore how the data extra data can improve the cell-type classification model and use it accordingly. Based on the project requirements, developing neural networks would be a promising approach for the classification of histopathology images of cancerous cells, since Convolutional Neural Networks (CNNs) have proven to be highly effective in image classification tasks, particularly in medical image analysis.
# 
# For the classification of isCancerous, a binary classification task, a simple CNN architecture with 2-3 convolutional layers, followed by max-pooling, batch normalization, and dropout layers can be used. The output layer would consist of a single sigmoid neuron, which would predict the probability of the image being cancerous. 
# 
# For the classification of cell-type, a multi-class classification task, a more complex CNN architecture could be employed. A deep CNN with multiple convolutional and pooling layers, followed by fully connected layers, and a softmax output layer could be used. This would enable the network to learn features at different levels of abstraction and improve the accuracy of the classification. 
# 
# To prevent overfitting, data augmentation techniques such as random rotations, flips, and zooms are used to generate additional training samples.
# 
# ### Evaluation Metric
# ----
# 
# The performance metric for both tasks can be the classification accuracy, which measures the percentage of correctly classified images. They will be also evaluated using precision, recall and F1 score. For isCancerous classification, accuracy is the main metric. For cell-type classification, the F1 score is the main metric as the classes are imbalanced. The target value for classification accuracy should be at least 90% for both tasks to achieve a good performance. 

# 
# # 1. Data
# ----
# 
# ### 1. 1 Data loading
# ----

# In[2]:


# Read datasets
main_data = pd.read_csv("../data/raw/data_labels_mainData.csv")
extra_data = pd.read_csv("../data/raw/data_labels_extraData.csv")

# Read patient images 
image_folder = "../data/raw/patch_images"
image_paths = [os.path.join(image_folder, filename) for filename in os.listdir(image_folder)]


# In[3]:


# Check the number of rows and columns in extra_data
print(main_data.shape)
main_data.head()


# In[4]:


# Check the samples on the dataset
print(extra_data.shape)
extra_data.head()


# ### 1.2 Target Value
# ----
# <br>
# 
# | Task | Label | Description         |
# |------|-------|---------------------|
# | 1    | 0     | No cancerous cells   |
# |      | 1     | Cancerous cells found|
# | 2    | 0     | Fibroblast cell type |
# |      | 1     | Inflammatory cell type|
# |      | 2     | Epithelial cell type |
# |      | 3     | Other cell types     |
# 

# ### 1.3 Missing Values
# ----

# In[5]:


# Find missing values in main_data
main_data_missing = main_data.isna().sum()
print(main_data_missing, "\n")

# Find missing values in extra_data
extra_data_missing = extra_data.isna().sum()
print(extra_data_missing)


# 
# # 2. Exploratory Data Analysis (EDA)
# ----
# 
# **Functions:**

# In[6]:


def plot_histograms(data, categorical_vars, subplot_num):
    for var in categorical_vars:
        values = data[var].unique()
        plt.subplot(subplot_num)
        plt.hist(data[var])
        plt.xticks(range(len(values)), values)
        plt.xlabel(var)
        plt.ylabel('Frequency')
        plt.title(f'Distribution of {var}')

def plot_images_by_category(main_data, category_column, category_value, num_images, figsize=(16,4)):
    """
    Display num_images number of random cells image based on their category value in the main_data DataFrame.
    
    Parameters:
    main_data (DataFrame): the DataFrame containing the image data
    category_column (str): the name of the column containing the category values (e.g., 'isCancerous')
    category_value (int): the category value to filter on (e.g., 0 for non-cancerous)
    num_images (int): the number of images to display
    figsize (tuple): the size of the plot figure
    
    Returns:
    None
    """
    
    # Filter the data by the category value
    filtered_data = main_data.loc[main_data[category_column] == category_value]
    
    # Get a random selection of images
    rand_data = random.sample(range(len(filtered_data)), num_images)
    
    # Plot the images
    fig, ax = plt.subplots(num_images//10, 10, figsize=figsize)
    
    for i, row in enumerate(filtered_data.iloc[rand_data].itertuples()):
        image_path = os.path.join(image_folder, row.ImageName)
        im = np.asarray(Image.open(image_path))
        ax[i//10, i%10].imshow(im, cmap='gray')
        ax[i//10, i%10].tick_params(axis='both', which='both', length=0, labelsize=0)
        
    plt.show()

def plot_segmented_images_by_category(data, category, category_index, num_images, image_paths, figsize=(10, 2.3)):
    """
    Display num_images number of segmented cell images based on their category index in the data DataFrame.
    
    Parameters:
    data (DataFrame): the DataFrame containing the image data and categories
    category (str): the name of the category column (e.g., 'isCancerous')
    category_index (int): the category index to filter on (e.g., 0 for non-cancerous)
    num_images (int): the number of images to display
    image_paths (list): the list of image paths
    figsize (tuple): the size of the plot figure
    
    Returns:
    None
    """
    # random.seed(999)

    # Create a list of indices corresponding to images of the specified category
    indices = np.where(data[category] == category_index)[0]

    random.shuffle(indices)
    
    # Load and process the first num_images images of the specified category
    fig, axs = plt.subplots(2, num_images, figsize=figsize)
    for i in range(num_images):
        # Load image
        img = cv2.imread(image_paths[indices[i]])
        
        # Convert image to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Threshold image to segment cells
        ret, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
        
        # Find contours of cells
        contours, hierarchy = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        # Draw contours on original image
        img_contours = np.copy(img)
        cv2.drawContours(img_contours, contours, -1, (0, 255, 0), 2)
        
        # Display images
        axs[0, i].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        axs[0, i].set_title("Original", fontsize=8)
        axs[0, i].tick_params(axis='both', which='both', length=0, labelsize=0)
        axs[1, i].imshow(cv2.cvtColor(img_contours, cv2.COLOR_BGR2RGB))
        axs[1, i].set_title("Segmented", fontsize=8)
        axs[1, i].tick_params(axis='both', which='both', length=0, labelsize=0)
    plt.show()


# ### 2.1 Evaluate the distribution of the target classes
# ----
# 
# Before proceeding with any analysis or modeling, it is essential to understand the distribution of the data. This section aims to evaluate the distribution of the main_data DataFrame.
# To start, we first check the number of rows and columns in the main_data and extra_data DataFrames using the shape attribute of a pandas DataFrame. This helps us understand the size and structure of the data we are working with.
# 
# Next, we generate histograms of the isCancerous and cellType variables using the plot_histograms() function. This function takes in the DataFrame and a list of categorical variables to plot, and generates a histogram for each variable. The histograms allow us to visualize the frequency distribution of the categorical variables, which helps us understand the composition of the data. The histograms reveal the relative frequency of each category, which can help identify class imbalances or skewed distributions that may impact subsequent analysis or modeling.
# 
# Based on these results below, it seems that the dataset is imbalanced, with more instances of non-cancerous cells and fibroblasts compared to other cell types. Additionally, there are more instances of non-cancerous cells in the extra data compared to cancerous cells.

# In[7]:


# Plot the histograms for main_data the first two subplots and extra_data in the last
fig, axs = plt.subplots(1, 3, figsize=(15,5))
plot_histograms(main_data, ['isCancerous'], 131)
plot_histograms(main_data, ['cellType'], 132)
plot_histograms(extra_data, ['isCancerous'], 133)
plt.show()


# ### 2.2 Plot Cancer Instances per Patient
# ----

# In[8]:


plt.figure(figsize=(20, 5))
y_pos = list(set(main_data["patientID"]))
x_pos = [len(main_data.loc[(main_data["patientID"]==i) & (main_data["isCancerous"]==1)]) for i in y_pos]
plt.bar(y_pos, x_pos, align='center', alpha=1)
plt.xticks(y_pos, y_pos)
plt.ylabel('Amount of cancer instances', fontsize=12)
plt.title('Cancer instances per Patient', fontsize=17)


# ### 2.2 Plot Cell-Type Instances per Patient
# ----

# In[9]:


plt.figure(figsize=(20, 5))
y_pos = list(set(main_data["patientID"]))
x_pos = [len(main_data.loc[(main_data["patientID"]==i) & (main_data["cellType"]==0)]) for i in y_pos]
x_pos2 = [len(main_data.loc[(main_data["patientID"]==i) & (main_data["cellType"]==1)]) for i in y_pos]
x_pos3 = [len(main_data.loc[(main_data["patientID"]==i) & (main_data["cellType"]==2)]) for i in y_pos]
x_pos4 = [len(main_data.loc[(main_data["patientID"]==i) & (main_data["cellType"]==3)]) for i in y_pos]
plt.bar(y_pos, x_pos, align='center', alpha=1, color='darkblue')
plt.bar(y_pos, x_pos2, align='center', alpha=1, color='green')
plt.bar(y_pos, x_pos3, align='center', alpha=1, color='peru')
plt.bar(y_pos, x_pos4, align='center', alpha=1, color='firebrick')
plt.xticks(y_pos, y_pos)
plt.ylabel('Amount of cells imported')
plt.legend(list(set(main_data["cellType"])), loc='upper left')


# ### 2.3 Relationship between classes
# ----
# 
# Check the relationship between the classes in main_data by getting the number of samples for each combination of isCancerous and cellType. Based on the output, it appears that there is only a single combination of isCancerous = 1 with any cellType, being this cellType = 2 (epithelial). 

# In[10]:


num_samples = main_data.groupby(['isCancerous', 'cellType']).size()
print(num_samples)


# ### 2.4 Plot of isCancerous images
# ----
# 
# We want to explore the images to see what the cancerous and non-cancerous cells look like and if there are any visible differences. Based on the EDA conducted below, it seems to be possible to predict labels according to color of image. At first glance the group of images where isCancer=0 (non-cancerous) seems to have a pink or lighter undertone. While the images where isCancer=1 (cancerous) have a purple or darker color. Making them somehow differentiable. One thing we could do with this information is to perform further analysis to see if this color difference is statistically significant and whether it can be used as a predictor for the isCancerous label.

# In[11]:


print("\nNon-cancer:")
plot_images_by_category(main_data, 'isCancerous', 0, 100, figsize=(10, 10))
print("Cancer:")
plot_images_by_category(main_data, 'isCancerous', 1, 100, figsize=(10, 10))


# ### 2.5 Plot of cellType Images
# ----
# 
# Visualizing the images by cell type can help us get a sense of what the differences between the classes might look like. These features, such as texture or shape of the cells in the images, may be useful in predicting the cell type for our task 2. Below we plot the images to visualize the different cell types and their morphology.
# 
# If there are major visual differences between the classes, it might be worth investigating those differences more closely to see if they can be quantified using features such as area and perimeter. 

# In[12]:


print("\nFibroblast:")
plot_images_by_category(main_data, 'cellType', 0, 20, figsize=(10, 2))
print("Inflammatory:")
plot_images_by_category(main_data, 'cellType', 1, 20, figsize=(10, 2))
print("Epithelial:")
plot_images_by_category(main_data, 'cellType', 2, 20, figsize=(10, 2))
print("Other:")
plot_images_by_category(main_data, 'cellType', 3, 20, figsize=(10, 2))


# ### 2.6 Image Segmentation per Cell-Type Image
# ----
# 
# To extract these relevant features from the cells for the model, we use image processing techniques. One common approach is to first segment the cells from the background using thresholding or edge detection methods. We first convert each image to grayscale and applie a threshold to segment the cells from the background. Then, it use the cv2.findContours() function to detect contours (i.e., the boundaries of the segmented cells). Finally, we plot the detected contours on the original image using cv2.drawContours(). The resulting images displayed show both the original images and their corresponding segmented versions with contours drawn on them for each cell type.
# 
# 
# The goal of image segmentation is to simplify and/or change the representation of an image into something that is more meaningful and easier to analyze. Having different segmentations for each cell type may be useful if the visual features of each cell type are distinct and can be reliably differentiated using segmentation. The contours of each cell type can then be analyzed to extract relevant features such as size, shape, and texture, which can be used to classify the cells into different types. However, from this analysis we deduct that the diffrences of contours are sublte for images in different categories. We may need to explore other feature extraction methods since it may not be possible to distinguish between categories based on contour information alone.

# In[13]:


# Calls the fucntionn plot_segmented_images_by_category and plots segmented images with contours for each category
print("\nFibroblast:")
plot_segmented_images_by_category(main_data, 'cellType', 0, 10, image_paths)
print("Inflammatory:")
plot_segmented_images_by_category(main_data, 'cellType', 1, 10, image_paths)
print("Epithelial:")
plot_segmented_images_by_category(main_data, 'cellType', 2, 10, image_paths)
print("Other:")
plot_segmented_images_by_category(main_data, 'cellType', 3, 10, image_paths)


# ### 2.7 Plot images by patientID
# ----
# 
# We now investigate the images by patientID from a subset of patients to gain more insights into our data. We can see the images of cells from the same patient share common morphological characteristics.

# In[14]:


print("\nPatient ID: 5")
plot_images_by_category(main_data, 'patientID', 5, 20, figsize=(10, 2))
print("Patient ID: 39")
plot_images_by_category(main_data, 'patientID', 39, 20, figsize=(10, 2))
print("Patient ID: 23")
plot_images_by_category(main_data, 'patientID', 23, 20, figsize=(10, 2))
print("Patient ID: 15")
plot_images_by_category(main_data, 'patientID', 15, 20, figsize=(10, 2))

