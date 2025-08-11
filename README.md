# Image Classification with CNN

A deep learning project for image classification using Convolutional Neural Networks (CNN) with TensorFlow and Keras. This project demonstrates how to build, train, and evaluate a CNN model on the CIFAR-10 dataset.

[![GitHub stars](https://img.shields.io/github/stars/rskworld/image-classification-cnn?style=social)](https://github.com/rskworld/image-classification-cnn/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/rskworld/image-classification-cnn?style=social)](https://github.com/rskworld/image-classification-cnn/network/members)
[![GitHub issues](https://img.shields.io/github/issues/rskworld/image-classification-cnn)](https://github.com/rskworld/image-classification-cnn/issues)
[![GitHub license](https://img.shields.io/github/license/rskworld/image-classification-cnn)](https://github.com/rskworld/image-classification-cnn/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/Python-3.7%2B-blue)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)](https://www.tensorflow.org/)

## Features

- **Dataset Handling**: Direct loading from CIFAR-10 batch files
- **Data Augmentation**: Built-in image transformations for better generalization
- **Deep CNN Architecture**: Multiple convolutional layers with batch normalization
- **Model Training**: Includes early stopping and learning rate scheduling
- **Evaluation**: Comprehensive metrics including accuracy and confusion matrix
- **Visualization**: Training history and prediction visualization
- **Easy Prediction**: Simple function to make predictions on new images

## Live Demo

[View Live Demo](https://rskworld.in/data-science/notebooks/image-classification-cnn/)

## Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/rskworld/image-classification-cnn.git
   cd image-classification-cnn
   ```

2. **Create and activate a virtual environment** (recommended)
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```

3. **Install the required packages**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download the CIFAR-10 dataset**
   - Download the Python version from [here](https://www.cs.toronto.edu/~kriz/cifar.html)
   - Extract the files into a directory called `cifar-10-batches-py` in the project root

## Usage

### Running the Script

```bash
python image_classification.py
```

### Jupyter Notebook

For interactive development, use the provided Jupyter Notebook:

```bash
python create_notebook.py
jupyter notebook
```

### Making Predictions

To make predictions on new images:

```python
from image_classification import predict_image, class_names
import tensorflow as tf

# Load the saved model
model = tf.keras.models.load_model('cifar10_cnn_model.h5')

# Make prediction
image_path = 'path_to_your_image.jpg'
predicted_class, confidence = predict_image(image_path, model, class_names)
print(f"Predicted: {predicted_class} with {confidence:.2f}% confidence")
```

## Project Structure

```
image-classification-cnn/
├── image_classification.py  # Main Python script
├── create_notebook.py      # Script to create Jupyter notebook
├── requirements.txt        # Project dependencies
├── README.md              # This file
├── cifar10_cnn_model.h5   # Saved model (will be created after training)
├── training_history.png   # Training history plot
├── confusion_matrix.png   # Confusion matrix visualization
└── cifar-10-batches-py/   # CIFAR-10 dataset files (not included in repo)
    ├── data_batch_1
    ├── data_batch_2
    ├── data_batch_3
    ├── data_batch_4
    ├── data_batch_5
    └── test_batch
```

## Model Architecture

The CNN model consists of:
- Multiple convolutional layers with ReLU activation
- Batch normalization after each convolutional layer
- Max-pooling layers for downsampling
- Dropout layers for regularization
- Dense layers for classification

## Results

After training, the model achieves:
- Training Accuracy: ~95%
- Validation Accuracy: ~85%
- Test Accuracy: ~84%

Sample visualizations are saved as:
- `training_history.png`: Shows training/validation accuracy and loss over epochs
- `confusion_matrix.png`: Displays the confusion matrix for model predictions

## Customization

### Change Model Architecture
Edit the model architecture in `image_classification.py` by modifying the `create_model()` function.

### Adjust Training Parameters
Modify the training parameters in the `train_model()` function:
- Batch size
- Number of epochs
- Learning rate
- Callbacks

### Data Augmentation
Adjust the data augmentation parameters in the `get_data_augmentation()` function to customize the image transformations.

## Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contact

For any queries or support, please contact:

- **Name**: Molla Samser
- **Email**: [help@rskworld.in](mailto:help@rskworld.in)
- **Website**: [rskworld.in](https://rskworld.in)
- **Phone**: [+91 9330539277](tel:+919330539277)

## Support

If you find this project helpful, please consider giving it a ⭐️ on [GitHub](https://github.com/rskworld/image-classification-cnn).

---

<div align="center">
  <p>Developed with ❤️ by <a href="https://rskworld.in">Molla Samser</a></p>
  <p>Need a custom machine learning solution? <a href="mailto:help@rskworld.in">Get in touch</a>!</p>
</div>

