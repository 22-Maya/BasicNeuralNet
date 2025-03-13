import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from collections import defaultdict
import numpy as np

# Load the training dataset
train_data = pd.read_csv('sign_mnist_13bal_train.csv')

# Separate the data (features) and the classes
X_train = train_data.drop('class', axis=1)  # Features (all columns except 'class')
X_train = X_train / 255.0  # Normalize pixel values
y_train = train_data['class']  # Target (class labels)

# Split into training and validation datasets (use different variable names)
X_split_train, X_val, y_split_train, y_val = train_test_split(X_train, y_train, test_size=30, random_state=50)

# Load the testing dataset
test_data = pd.read_csv('sign_mnist_13bal_test.csv')
X_test = test_data.drop('class', axis=1) / 255.0  # Normalize pixel values
y_test = test_data['class']

# Update the neural net design
neural_net_model = MLPClassifier(hidden_layer_sizes=(64, 32),
                                 random_state=42, 
                                 max_iter=500, 
                                 tol=0.001)

# Train the model on the split training dataset
neural_net_model.fit(X_split_train, y_split_train)

# Determine model architecture
layer_sizes = [neural_net_model.coefs_[0].shape[0]]  # Start with the input layer size
layer_sizes += [coef.shape[1] for coef in neural_net_model.coefs_]  # Add sizes of subsequent layers
layer_size_str = " x ".join(map(str, layer_sizes))
print(f"Training set size: {len(y_split_train)}")
print(f"Layer sizes: {layer_size_str}")

# Predict on validation and test sets
y_pred_val = neural_net_model.predict(X_val)
y_pred_test = neural_net_model.predict(X_test)

# Print classification reports for validation and test sets
print("\nValidation Set Classification Report:")
print(classification_report(y_val, y_pred_val, zero_division=0))
print("\nTest Set Classification Report:")
print(classification_report(y_test, y_pred_test, zero_division=0))

# Confusion matrix analysis to identify most misidentified letters
conf_matrix = confusion_matrix(y_test, y_pred_test)
misidentifications = np.sum(conf_matrix, axis=1) - np.diag(conf_matrix)
most_misidentified_classes = np.argsort(misidentifications)[::-1][:3]

print("\nMost misidentified letters:")
for class_id in most_misidentified_classes:
    print(f"Class {class_id} was misidentified {misidentifications[class_id]} times.")

# Overall accuracy
overall_accuracy_test = np.trace(conf_matrix) / np.sum(conf_matrix) * 100
print(f"\nOverall Test Accuracy: {overall_accuracy_test:.2f}%")