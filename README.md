# EuroSAT Satellite Image Classification
### _Classifying land use and land cover from RGB satellite images using a multi-layer perceptron_

## Table of Contents

- [Introduction](#introduction)
- [Data Pre-processing](#data-pre-processing)
- [Model Training](#model-training)
  - [Hyperparameter Tuning](#hyperparameter-tuning)
  - [Cross-validation](#cross-validation)
- [Dimensionality Reduction](#dimensionality-reduction)
- [Running the Notebook](#running-the-notebook)

## Introduction

Given a satellite image, can we tell whether it shows a forest, a residential area or a field of crops? The aim of this project is to train a multi-layer perceptron (MLP) to distinguish between the 10 land use and land cover classes in the [EuroSAT RGB dataset](https://zenodo.org/records/7711097).

I completed this project as part of the Data Mining & Machine Learning module (24COC131). The [Jupyter notebook](F135093.ipynb) walks through each experiment and its results. The functions used to load the images, train the models and plot the results are in [coc131_cw.py](coc131_cw.py).

## Data Pre-processing

Each image is resized to 32 × 32 pixels. With three colour channels per pixel, flattening the image gives us 3,072 input features. The name of the folder containing the image determines its class.

The histograms below show how standardising each feature to have a mean of 0 and a standard deviation of 1 changes the distribution of pixel values.

![Distribution of pixel values before and after standardisation](q2.png)

## Model Training

### Hyperparameter Tuning

To see how each parameter affects the accuracy of the model, we vary the optimiser, learning rate, batch size, number of hidden layers, neurons per layer and activation function.

#### Optimiser and learning rate

Stochastic gradient descent (SGD) achieved a higher test accuracy than Adam. We then tested different learning rates with SGD and selected **0.001**.

| Optimiser | Learning rate |
| :---: | :---: |
| ![Test accuracy for Adam and SGD](q3-2.png) | ![Test accuracy at each learning rate](q3-4.png) |

#### Batch size and activation function

We selected a batch size of **32** for the activation function comparison. ReLU achieved **64.26%** test accuracy, ahead of both tanh and logistic.

| Batch size | Activation function |
| :---: | :---: |
| ![Test accuracy by batch size](q3-6.png) | ![Test accuracy for ReLU, tanh and logistic activation functions](q3-8.png) |

#### Hidden layers

Would adding a second hidden layer improve accuracy? We first increased the size of a single hidden layer from 64 to 512 neurons. We then kept the first layer at 512 neurons and varied the size of the second.

| One hidden layer | Two hidden layers |
| :---: | :---: |
| ![Test accuracy as the first hidden layer grows from 64 to 512 neurons](q3-10.png) | ![Test accuracy with 512 neurons in the first layer and 64 to 512 in the second](q3-11.png) |

The single layer of 512 neurons achieved **66.84%** accuracy. The best two-layer network had 512 and 256 neurons respectively and scored **66.60%**, so we kept the single layer for the remaining experiments.

#### Regularisation

We then varied the strength of L2 regularisation (`alpha`). Accuracy peaked at **67.31%** on the test split with an alpha of **0.1**. As we used this split to select alpha, the score is part of the tuning results.

![Effect of L2 regularisation strength on classification accuracy](q4.png)

### Cross-validation

Does preserving the proportion of each class in every fold improve accuracy? We compared two approaches using 5-fold cross-validation.

| Method | Mean accuracy |
| --- | ---: |
| K-Fold | 67.67% |
| Stratified K-Fold | 67.24% |

The mean accuracies differed by just 0.43 percentage points. The paired t-test gave a p-value of 0.3753, so the difference was not statistically significant at the 5% level.

![Distribution of accuracy scores across the five folds for each method](q5.png)

## Dimensionality Reduction

Finally, we use Locally Linear Embedding (LLE) to represent each image as a point in two dimensions. The notebook explores how changing the number of neighbours affects the way images group together.

| 40 neighbours | 120 neighbours |
| :---: | :---: |
| ![EuroSAT images projected into two dimensions using 40 neighbours, coloured by class](q6-1.png) | ![EuroSAT images projected into two dimensions using 120 neighbours, coloured by class](q6-2.png) |

## Running the Notebook

Clone the repository and install the Python dependencies.

```bash
git clone https://github.com/NeilVaria/eurosat_classification.git
cd eurosat_classification
python -m pip install notebook numpy scipy scikit-learn matplotlib pillow
```

Download `EuroSAT_RGB.zip` from [Zenodo](https://zenodo.org/records/7711097) and extract it into the `dataset` folder. The loader expects the 10 class folders directly inside `dataset/EuroSAT_RGB/`, for example `dataset/EuroSAT_RGB/Forest/Forest_1.jpg`.

Start Jupyter from the repository root and run the cells in order.

```bash
python -m notebook F135093.ipynb
```
