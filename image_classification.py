#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Image Classification with CNN
===========================
A deep learning project for image classification using Convolutional Neural Networks.

Author: Molla Samser
Email: help@rskworld.in
Website: rskworld.in
Phone: +91 9330539277
"""

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import os
import pickle

# Set random seed for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

def unpickle(file):
    """Unpickle the CIFAR-10 data files."""
    with open(file, 'rb') as fo:
        dict = pickle.load(fo, encoding='bytes')
    return dict

def load_cifar10_data(data_dir):
    """Load CIFAR-10 data from batch files."""
    # Load training data
    train_data = []
    train_labels = []
    
    # Load all training batches (1-5)
    for i in range(1, 6):
        batch_file = os.path.join(data_dir, f'data_batch_{i}')
        batch_dict = unpickle(batch_file)
        
        if i == 1:
            train_data = batch_dict[b'data']
            train_labels = batch_dict[b'labels']
        else:
            train_data = np.vstack((train_data, batch_dict[b'data']))
            train_labels = np.hstack((train_labels, batch_dict[b'labels']))
    
    # Convert to numpy arrays
    train_data = train_data.reshape((len(train_data), 3, 32, 32)).transpose(0, 2, 3, 1)
    train_labels = np.array(train_labels)
    
    # Load test data
    test_dict = unpickle(os.path.join(data_dir, 'test_batch'))
    test_data = test_dict[b'data'].reshape((len(test_dict[b'data']), 3, 32, 32)).transpose(0, 2, 3, 1)
    test_labels = np.array(test_dict[b'labels'])
    
    # Normalize pixel values to be between 0 and 1
    train_data = train_data.astype('float32') / 255.0
    test_data = test_data.astype('float32') / 255.0
    
    return (train_data, train_labels), (test_data, test_labels)

# Define class names
class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

# Load the data
print("Loading CIFAR-10 dataset from batch files...")
# Update this path to point to your CIFAR-10 batch files directory
cifar10_dir = 'cifar-10-batches-py'  # Directory containing the batch files
try:
    (train_images, train_labels), (test_images, test_labels) = load_cifar10_data(cifar10_dir)
    print("Dataset loaded successfully!")
    print(f"Training images shape: {train_images.shape}")
    print(f"Training labels shape: {train_labels.shape}")
    print(f"Test images shape: {test_images.shape}")
    print(f"Number of classes: {len(class_names)}")
except Exception as e:
    print(f"Error loading dataset: {e}")
    print("Please make sure the CIFAR-10 batch files are in the correct directory.")
    print("You can download them from: https://www.cs.toronto.edu/~kriz/cifar.html")
    print("The directory should contain files like: data_batch_1, data_batch_2, ..., test_batch")
    exit(1)

# Display sample images
def show_sample_images(images, labels, num_images=5):
    plt.figure(figsize=(10, 2))
    for i in range(num_images):
        plt.subplot(1, num_images, i+1)
        plt.imshow(images[i])
        plt.title(class_names[labels[i]])
        plt.axis('off')
    plt.show()

print("\nSample training images:")
show_sample_images(train_images, train_labels)

# Data Augmentation
datagen = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    zoom_range=0.1
)
datagen.fit(train_images)

# Build the CNN model
model = models.Sequential([
    # Convolutional layers
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
    layers.BatchNormalization(),
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.2),
    
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.3),
    
    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.4),
    
    # Dense layers
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])

# Compile the model
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Display model summary
model.summary()

# Train the model
print("\nTraining the model...")
history = model.fit(
    datagen.flow(train_images, train_labels, batch_size=64),
    epochs=50,
    validation_data=(test_images, test_labels),
    callbacks=[
        tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(factor=0.1, patience=5)
    ]
)

# Evaluate the model
test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=2)
print(f"\nTest accuracy: {test_acc*100:.2f}%")

# Plot training history
def plot_history(history):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot accuracy
    ax1.plot(history.history['accuracy'], label='Training Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    
    # Plot loss
    ax2.plot(history.history['loss'], label='Training Loss')
    ax2.plot(history.history['val_loss'], label='Validation Loss')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.show()

plot_history(history)

# Generate predictions
y_pred = model.predict(test_images)
y_pred_classes = np.argmax(y_pred, axis=1)

# Generate classification report
print("\nClassification Report:")
print(classification_report(test_labels, y_pred_classes, target_names=class_names))

# Generate confusion matrix
def plot_confusion_matrix(y_true, y_pred, classes):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes,
                yticklabels=classes)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    plt.show()

plot_confusion_matrix(test_labels, y_pred_classes, class_names)

# Save the model
model.save('cifar10_cnn_model.h5')
print("\nModel saved as 'cifar10_cnn_model.h5'")

# Function to make predictions on new images
def predict_image(image_path, model, class_names):
    img = tf.keras.preprocessing.image.load_img(image_path, target_size=(32, 32))
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0) / 255.0
    
    predictions = model.predict(img_array)
    predicted_class = class_names[np.argmax(predictions[0])]
    confidence = 100 * np.max(predictions[0])
    
    plt.imshow(img)
    plt.title(f"Predicted: {predicted_class}\nConfidence: {confidence:.2f}%")
    plt.axis('off')
    plt.show()
    
    return predicted_class, confidence

print("\nTo make predictions on new images, use the predict_image() function.")
print("Example: predict_image('path_to_image.jpg', model, class_names)")
