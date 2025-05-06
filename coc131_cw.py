import numpy as np
from PIL import Image
import sklearn 
import time
import csv
import os

import sklearn.model_selection

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
from sklearn.exceptions import ConvergenceWarning
from tqdm import tqdm

import warnings
# Suppress warnings
warnings.filterwarnings("ignore", category=ConvergenceWarning)

# Parallelization import
from joblib import Parallel, delayed

# Please write the optimal hyperparameter values you obtain in the global variable 'optimal_hyperparm' below. This
# variable should contain the values when I look at your submission. I should not have to run your code to populate this
# variable.
optimal_hyperparam = {}

"""
-----------------------------
| External Helper functions |
-----------------------------
"""

def train_model(params, x_train, y_train, x_val, y_val):
    try:
        hidden_layer_sizes = (params['nodes'],) * params['layers']

        mlp = MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            activation=params['activation'],
            alpha=params['alpha'],
            solver=params['optimizer'],
            learning_rate_init=params['learning_rate'],
            batch_size=params['batch_size'],
            max_iter=1000,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10,
            verbose=False,
        )

        # Fit the model
        mlp.fit(x_train, y_train)

        # Validate the model
        val_score = mlp.score(x_val, y_val)

        return val_score, params
    except Exception as e:
        print(f"Error training model with params {params}: {e}")
        return -1.0, params

class COC131:
    """
    --------------------
    | Helper functions |
    --------------------
    """
    def load_imgs(self, path):
        """
        Function loads an image from the given path then:
        - Resizes the image to 32x32
        - Converts the image to a numpy array
        - Flattens the image in row major order
        - Converts the image to float

        path: str -> path to the image
        return: numpy array -> resized, flattened image
        """
        return np.array(Image.open(path).resize((32, 32)), dtype=float).flatten(order='C')
    


    """
    ------------------------
    | Assignment Questions |
    ------------------------
    """
    def q1(self, filename=None):
        """
        This function should be used to load the data. To speed-up processing in later steps, lower resolution of the
        image to 32*32. The folder names in the root directory of the dataset are the class names. After loading the
        dataset, you should save it into an instance variable self.x (for samples) and self.y (for labels). Both self.x
        and self.y should be numpy arrays of dtype float.

        :param filename: this is the name of an actual random image in the dataset. You don't need this to load the
        dataset. This is used by me for testing your implementation.
        :return res1: a one-dimensional numpy array containing the flattened low-resolution image in file 'filename'.
        Flatten the image in the row major order. The dtype for the array should be float.
        :return res2: a string containing the class name for the image in file 'filename'. This string should be same as
        one of the folder names in the originally shared dataset.

        NV: Modify dataset path if needed. The path to dataset should be relative to the location of this file.
        """

        dataset_path = 'dataset/EuroSAT_RGB'    

        images = []
        labels = []
        self.classnames = {} # Store original class names in dict

        n = 0

        # Loop through each class folder
        for label in os.listdir(dataset_path):
            # Loop through each image in the class folder
            if label == '.DS_Store':
                continue
            for image_name in os.listdir(os.path.join(dataset_path, label)):
                image_path = os.path.join(dataset_path, label, image_name)
                image = self.load_imgs(image_path)
                images.append(image)
                labels.append(n)
                if n not in self.classnames:
                    self.classnames[n] = label
            n += 1

        # Convert images and labels to numpy arrays and set dtype to float        
        
        self.x = np.array(images, dtype=np.float32)
        self.y = np.array(labels, dtype=np.float32)

        # When filename is provided, return the corresponding image and class name
        if filename:
            res2 = filename.split('/')[-2] # Extract class name from filename (second to last part of path)
            res1 = self.load_imgs(filename)
        else:
            res1 = np.zeros(1)
            res2 = ''

        return res1, res2


    def q2(self, inp):
        """
        This function should compute the standardized data from a given 'inp' data. The function should work for a
        dataset with any number of features.

        :param inp: an array from which the standardized data is to be computed.
        :return res2: a numpy array containing the standardized data with standard deviation of 2.5. The array should
        have the same dimensions as the original data
        :return res1: sklearn object used for standardization.
        """

        scaler = sklearn.preprocessing.StandardScaler()

        # Fit the scaler to the data
        scaler.fit(inp)

        # Transform the data
        inp_scaled = scaler.transform(inp)

        # Standardize the data to have a standard deviation of 2.5
        res2 = np.array(inp_scaled * 2.5)

        res1 = inp_scaled

        return res2, res1

    def q3(self, test_size=None, pre_split_data=None, hyperparam=None):
        """
        This function should build a MLP Classifier using the dataset loaded in function 'q1' and evaluate model
        performance. You can assume that the function 'q1' has been called prior to calling this function. This function
        should support hyperparameter optimizations.

        :param test_size: the proportion of the dataset that should be reserved for testing. This should be a fraction
        between 0 and 1.
        :param pre_split_data: Can be used to provide data already split into training and testing.
        :param hyperparam: hyperparameter values to be tested during hyperparameter optimization.
        :return: The function should return 1 model object and 3 numpy arrays which contain the loss, training accuracy
        and testing accuracy after each training iteration for the best model you found.
        
        NV: hyperparam is a dict of hyperparameters. Each entry is a different set of hyperparameters, where the key represents
        the hyperparameter name and the value represents the hyperparameter value. For example, if you want to test different
        values of optimizers and learning rates, you can pass a dictionary like this:
        hyperparam = {
            'optimizer': ['adam', 'sgd'],
            'learning_rate': [0.001, 0.01, 0.1]
        }
        This will test all combinations of the provided hyperparameters using grid search.
        """

        start_time = time.time()

        n_iter = 750

        if pre_split_data is not None:
            x_train, x_test, y_train, y_test = pre_split_data
        else:
            # Split the data into training and testing sets
            x_train, x_test, y_train, y_test = train_test_split(self.x, self.y, test_size=test_size, random_state=42)

        # normalize data
        scaler = StandardScaler()

        x_train = scaler.fit_transform(x_train).astype(np.float32)
        x_test = scaler.transform(x_test).astype(np.float32)
        # Convert labels to integers
        y_train = y_train.astype(int)
        y_test = y_test.astype(int)

        if not hyperparam:
            print("Hyperparameters not provided.")
            return None, None, None, None
        
        param_combinations = []
        print("Generating hyperparameter combinations...")

        for i in range (n_iter):
            params = {}
            for key, value in hyperparam.items():
                if isinstance(value, list):
                    params[key] = np.random.choice(value)
                elif isinstance(value, tuple):
                    min_value, max_value = value
                    log_min, log_max = np.log10(min_value), np.log10(max_value)
                    params[key] = 10 ** np.random.uniform(log_min, log_max)
                else:
                    params[key] = value
            
            param_combinations.append(params)
        
        print("Hyperparameter combinations generated.")

        # Generating subset of data for tuning
        x_train_hp, x_val_hp, y_train_hp, y_val_hp = train_test_split(x_train, y_train, test_size=0.25, random_state=42)

        print("Starting hyperparameter tuning...")
        # Parallelize the training process
        results = Parallel(n_jobs=-1, verbose=0)(
            delayed(train_model)(params, x_train_hp, y_train_hp, x_val_hp, y_val_hp) 
            for params in tqdm(param_combinations, desc="Hyperparameter tuning", total=len(param_combinations))
        )
        print("Hyperparameter tuning completed.")

        # Extract the best model based on validation score
        best_score, best_params = max(results, key=lambda x: x[0])
        print(f"Best score: {best_score}")
        print(f"Best parameters: {best_params}")

        end_time = time.time()

        print(f"Time taken for hyperparameter tuning: {end_time - start_time} seconds")

        csv_file = 'hyperparameter_tuning_results.csv'
        with open(csv_file, 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['Hyperparameters', 'Validation Score'])
            for score, params in results:
                writer.writerow([params, score])
        print(f"Results saved to {csv_file}")





        res1 = object()
        res2 = np.zeros(1)
        res3 = np.zeros(1)
        res4 = np.zeros(1)

        return res1, res2, res3, res4

    def q4(self):
        """
        This function should study the impact of alpha on the performance and parameters of the model. For each value of
        alpha in the list below, train a separate MLPClassifier from scratch. Other hyperparameters for the model can
        be set to the best values you found in 'q3'. You can assume that the function 'q1' has been called
        prior to calling this function.

        :return: res should be the data you visualized.
        """

        alpha_values = [0, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 50, 100]

        res = np.zeros(1)

        return res

    def q5(self):
        """
        This function should perform hypothesis testing to study the impact of using CV with and without Stratification
        on the performance of MLPClassifier. Set other model hyperparameters to the best values obtained in the previous
        questions. Use 5-fold cross validation for this question. You can assume that the function 'q1' has been called
        prior to calling this function.

        :return: The function should return 4 items - the final testing accuracy for both methods of CV, p-value of the
        test and a string representing the result of hypothesis testing. The string can have only two possible values -
        'Splitting method impacted performance' and 'Splitting method had no effect'.
        """

        res1 = 0
        res2 = 0
        res3 = 0
        res4 = ''

        return res1, res2, res3, res4

    def q6(self):
        """
        This function should perform unsupervised learning using LocallyLinearEmbedding in Sklearn. You can assume that
        the function 'q1' has been called prior to calling this function.

        :return: The function should return the data you visualize.
        """

        res = np.zeros(1)

        return res
    

def main():
    """
    Function to test the class and its methods without reloading notebook kernal.
    """

    # Create an instance of the class
    coc131 = COC131()

    # Q1
    filename = 'EuroSAT_RGB/Industrial/Industrial_2482.jpg'
    res1, res2 = coc131.q1()

    # Q2
    scaled_data, scaled_obj = coc131.q2(coc131.x)

    # Q3
    hyperparams = {
        'optimizer': ['adam', 'sgd', 'lbfgs'],
        'alpha': (0.0001, 0.1),
        'learning_rate': (0.0001, 0.01),
        'batch_size': [32, 64, 128],
        'nodes': [32, 64, 128, 256],
        'layers': [1, 2, 3],
        'activation': ['relu', 'tanh', 'logistic'],
    }

    res1, res2, res3, res4 = coc131.q3(test_size=0.3, hyperparam=hyperparams)

main()