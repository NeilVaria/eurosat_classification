from matplotlib import pyplot as plt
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
from sklearn.manifold import LocallyLinearEmbedding
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix
from sklearn.exceptions import ConvergenceWarning

from scipy.stats import ttest_ind
from scipy.stats import ttest_rel

# Parallelization import (only import if joblib is installed) This is useful for speeding up the training process
# from joblib import Parallel, delayed

# Please write the optimal hyperparameter values you obtain in the global variable 'optimal_hyperparm' below. This
# variable should contain the values when I look at your submission. I should not have to run your code to populate this
# variable.
optimal_hyperparam = {
    'optimizer': 'sgd',
    'learning_rate': 0.001,
    'batch_size': 32,
    'hidden_layer_sizes': (512,),
    'activation': 'relu',
    'alpha': 0.1
}

"""
-----------------------------
| External Helper functions |
-----------------------------
"""
# This function is set outside the class for compatibility with the parallelization process.
def train_model(params, x_train, y_train, x_test, y_test, early_stopping=True):
    """
    Function to train the MLPClassifier with the given hyperparameters and data.
    Evaluates the model on the test set and returns the model, training loss, validation accuracy, and test accuracy.
    :param params: dict -> hyperparameters for the model
    :param x_train: numpy array -> training data
    :param y_train: numpy array -> training labels
    :param x_test: numpy array -> testing data
    :param y_test: numpy array -> testing labels

    :return: trained model, training loss, validation accuracy, test accuracy
    """

    try:
        mlp = MLPClassifier(
            hidden_layer_sizes=params['hidden_layer_sizes'],
            activation=params['activation'],
            alpha=params['alpha'],
            solver=params['optimizer'],
            learning_rate_init=params['learning_rate'],
            batch_size=params['batch_size'],
            max_iter=50,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10,
            verbose=False,
        )

        # Fit the model
        mlp.fit(x_train, y_train)

        train_loss = np.asarray(mlp.loss_curve_)
        val_acc    = np.asarray(mlp.validation_scores_)

        # Get the testing accuracy
        test_acc = mlp.score(x_test, y_test)

        # Return the model and results
        return mlp, train_loss, val_acc, test_acc, params
    except ConvergenceWarning as cw:
        return None, None, None, -1.0, params
    except Exception as e:
        print(f"Error training model: {e}")
        return None, None, None, -1.0, params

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

        :param: path: str -> path to the image
        :return: numpy array -> resized, flattened image
        """
        try:
            image = np.array(Image.open(path).resize((32, 32)), dtype=float).flatten(order='C')
        except Exception as e:
            print(f"Error loading image {path}: {e}")
            return None
        
        return image
    
    def test_n_neighbors_lle(self, neighbor_values_list, sample_fraction=0.05, n_components=2):
        """
        Tests different n_neighbors values for LocallyLinearEmbedding on a subset of the data.
        Prints the reconstruction error for each and optionally plots the embedding.

        :param neighbor_values_list: A list of n_neighbors values to test 
        :param sample_fraction: Fraction of the data to use for testing 
        :param n_components: Number of components for LLE (use 2 for 2D embedding)
        """

        print(f"Testing LLE n_neighbors on {sample_fraction*100:.0f}% of the data")

        # Create a subset of the data for faster testing

        X_subset, _, y_subset, _ = train_test_split(
            self.x, self.y, 
            test_size=(1-sample_fraction), 
            train_size=sample_fraction,   
            stratify=self.y, 
            random_state=42
        )

        # Scale the subset
        scaler = StandardScaler()
        X_subset_scaled = scaler.fit_transform(X_subset)

        results = []

        for n_val in neighbor_values_list:
            print(f"Testing with n_neighbors = {n_val}")

            lle = LocallyLinearEmbedding(
                n_neighbors=n_val,
                n_components=n_components,
                random_state=42,
                n_jobs=-1
            )

            X_lle_subset = lle.fit_transform(X_subset_scaled)
            reconstruction_error = lle.reconstruction_error_
            print(f" Reconstruction Error: {reconstruction_error:.4f}")
            results.append({'n_neighbors': n_val, 'reconstruction_error': reconstruction_error})

            # Plot the embedding for qualative analysis
            plt.figure(figsize=(7, 6))
            scatter = plt.scatter(X_lle_subset[:, 0], X_lle_subset[:, 1], c=y_subset, cmap='viridis', s=10, alpha=0.7)

            plt.title(f"LLE (n_neighbors={n_val}) on {sample_fraction*100:.0f}% data\nReconstruction Error: {reconstruction_error:.4f}")
            plt.xlabel("LLE Component 1")
            plt.ylabel("LLE Component 2")
            plt.grid(True, linestyle='--', alpha=0.5)
            plt.show()


        
        print("LLE n_neighbors Test Summary")
        for res in sorted(results, key=lambda x: x['reconstruction_error']):
            print(f"n_neighbors: {res['n_neighbors']}, Reconstruction Error: {res['reconstruction_error']:.4f}")


    
    """
    ----------------------
    | Plotting functions |
    ----------------------
    """
    
    def plot_standardisation_effect(self, original, standardised, fname=None):
        """
        Function that calculates and plots the average pixel distribution before and after standardisation.

        :param original: Numpy array of the original flattened dataset (self.x).
        :param standardised: Numpy array of the standardised flattened dataset (output from q2).
        """
        # Calculate the average pixel values across all images
        average_original_pixels = np.mean(original, axis=0)
        average_standardised_pixels = np.mean(standardised, axis=0)

        plt.figure(figsize=(12, 6))

        # Histogram of average original pixel values
        plt.subplot(1, 2, 1)
        plt.hist(average_original_pixels.ravel(), bins=50, color='blue', alpha=0.7)
        plt.title("Average Pixel Intensity Distribution (Original)")
        plt.xlabel("Average Pixel Value")
        plt.ylabel("Frequency")
        plt.grid(True)

        # Histogram of average standardised pixel values
        plt.subplot(1, 2, 2)
        plt.hist(average_standardised_pixels.ravel(), bins=50, color='green', alpha=0.7)
        plt.title("Average Pixel Intensity Distribution (Standardised)")
        plt.xlabel("Average Pixel Value (Standardised)")
        plt.ylabel("Frequency")
        plt.grid(True)

        plt.tight_layout()

        if fname:
            plt.savefig(fname, dpi=300, bbox_inches="tight")
            print(f"Figure saved to {fname}")

        plt.show()

    def plot_lle_embedding(self, X_lle, y_labels=None, title="LLE Embedding", fname=None):
        """
        Plots the 2D LLE embedding.

        :param X_lle: The 2D data transformed by LLE (n_samples, 2).
        :param y_labels: Optional array of labels for coloring the points.
        :param title: Optional title for the plot.
        :param fname: Optional filename to save the plot.
        """

        plt.figure(figsize=(10, 8))
        
        if y_labels is not None:
            # If classnames are available and match the number of unique labels, use them for a legend
            unique_labels = np.unique(y_labels)
            if hasattr(self, 'classnames') and len(self.classnames) >= len(unique_labels):
                scatter = plt.scatter(X_lle[:, 0], X_lle[:, 1], c=y_labels, cmap='viridis', s=15, alpha=0.7)
                # Create a legend with class names
                legend_labels = [self.classnames.get(int(label), f"Class {int(label)}") for label in unique_labels]
                # Create proxy artists for the legend
                handles = [plt.Line2D([0], [0], marker='o', color='w', label=lbl,
                                      markerfacecolor=scatter.cmap(scatter.norm(val)), markersize=8)
                           for val, lbl in zip(unique_labels, legend_labels)]
                plt.legend(handles=handles, title="Classes", bbox_to_anchor=(1.05, 1), loc='upper left')
            else: # Fallback to default legend if classnames are not suitable
                scatter = plt.scatter(X_lle[:, 0], X_lle[:, 1], c=y_labels, cmap='viridis', s=15, alpha=0.7)
                plt.colorbar(scatter, label='Class Label')
        else:
            plt.scatter(X_lle[:, 0], X_lle[:, 1], s=15, alpha=0.7)
            
        plt.title(title)
        plt.xlabel("LLE Component 1")
        plt.ylabel("LLE Component 2")
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.axhline(0, color='black', linewidth=0.5)
        plt.axvline(0, color='black', linewidth=0.5)
        plt.tight_layout(rect=[0, 0, 0.85, 1]) 

        if fname:
            plt.savefig(fname, dpi=300, bbox_inches="tight")
            print(f"LLE embedding plot saved to {fname}")
            
        plt.show()



    def plot_learning_curves(self, train_loss, val_scores, fname=None):
        """
        Plots the learning curves for training loss and validation accuracy.

        :param train_loss: List of training loss values.
        :param val_scores: List of validation accuracy values.
        :param fname: Optional filename to save the plot.
        """
        train_loss = np.asarray(train_loss, dtype=float)
        val_scores = np.asarray(val_scores, dtype=float)
        epochs     = np.arange(1, len(train_loss) + 1)

        fig, ax1 = plt.subplots(figsize=(6, 4))

        # --- training loss (left y‑axis) -------------------------------------
        ax1.plot(epochs, train_loss,
                label="Training loss", linewidth=2)
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.grid(True, which="both", linestyle="--", linewidth=0.5)

        # --- validation metric (right y‑axis) --------------------------------
        ax2 = ax1.twinx()

        # If scores look like accuracy (0–1), label accordingly
        if 0.0 <= val_scores.min() and val_scores.max() <= 1.0:
            ax2.set_ylabel("Validation accuracy")
        else:
            ax2.set_ylabel("Validation loss")

        ax2.plot(epochs, val_scores,
                color="tab:orange", label="Validation", linewidth=2, linestyle="--")

        # --- legend ----------------------------------------------------------
        lines  = ax1.get_lines() + ax2.get_lines()
        labels = [l.get_label() for l in lines]
        ax1.legend(lines, labels, loc="upper right")

        plt.title("Learning curves – best MLP run")
        plt.tight_layout()

        if fname:
            plt.savefig(fname, dpi=300, bbox_inches="tight")
            print(f"Figure saved to {fname}")

        plt.show()

    def plot_cv_comparison(self, scores_no_strat, scores_strat, p_value, hypothesis_result, fname=None):
        """
        Visualizes the comparison of cross-validation scores with and without stratification.

        :param scores_no_strat: Numpy array of accuracy scores from CV without stratification.
        :param scores_strat: Numpy array of accuracy scores from CV with stratification.
        :param p_value: The p-value from the hypothesis test.
        :param hypothesis_result: String representing the result of the hypothesis test.
        :param fname: Optional filename to save the plot.
        """
        data_to_plot = [scores_no_strat, scores_strat]
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        box_parts = ax.boxplot(data_to_plot, patch_artist=True, widths=0.6)
        
        colors = ['lightblue', 'lightgreen']
        for patch, color in zip(box_parts['boxes'], colors):
            patch.set_facecolor(color)
            
        ax.set_xticks([1, 2])
        ax.set_xticklabels(['CV without Stratification', 'CV with Stratification'])
        ax.set_ylabel('Accuracy Score')
        ax.set_title('Comparison of Cross-Validation Methods')
        ax.yaxis.grid(True, linestyle='--', which='major', color='grey', alpha=.25)
        
        # Add text for p-value and hypothesis result
        text_str = f"P-value: {p_value:.4f}\nResult: {hypothesis_result}"
        ax.text(0.05, 0.05, text_str, transform=ax.transAxes, fontsize=10,
                verticalalignment='bottom', bbox=dict(boxstyle='round,pad=0.5', fc='wheat', alpha=0.5))
                
        plt.tight_layout()
        
        if fname:
            plt.savefig(fname, dpi=300, bbox_inches="tight")
            print(f"CV comparison plot saved to {fname}")
            
        plt.show()
    
    def plot_confusion_matrix(self, model, x_test, y_test, class_names=None, title='Confusion Matrix', cmap=plt.cm.Blues, fname=None):
        """
        Makes predictions using the provided model and plots a confusion matrix.

        :param model: The trained scikit-learn model object.
        :param x_test: Test features (numpy array).
        :param y_test: True labels for the test set (numpy array).
        :param class_names: Optional list of class names for display on the matrix axes.
                            If None, uses sorted unique labels.
        :param title: Title for the plot.
        :param cmap: Colormap for the confusion matrix.
        :param fname: Optional filename to save the plot.
        """

        # Make predictions
        y_pred = model.predict(x_test)

        # Compute confusion matrix
        cm = confusion_matrix(y_test, y_pred)

        # Determine display labels
        if class_names is None:
            # Use sorted unique labels from y_test if class_names is not provided
            unique_labels_test = np.unique(y_test)
            if hasattr(self, 'classnames') and len(self.classnames) >= len(unique_labels_test):
                display_labels = [self.classnames.get(int(label), str(int(label))) for label in sorted(unique_labels_test)]
            else: 
                display_labels = [str(int(label)) for label in sorted(np.unique(y_test))]
        else:
            display_labels = class_names
        
        # Plot the confusion matrix
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=display_labels)
        
        fig, ax = plt.subplots(figsize=(10, 8)) 
        disp.plot(ax=ax, cmap=cmap, xticks_rotation='vertical', values_format='d')
        
        ax.set_title(title)
        plt.tight_layout()

        if fname:
            plt.savefig(fname, dpi=300, bbox_inches="tight")
            print(f"Confusion matrix plot saved to {fname}")
            
        plt.show()

    def plot_tuning_results(self, results, param_name="hyper-param", fname=None):
        """
        Plots the results of hyperparameter tuning.

        :param results: List of tuples containing parameter values and corresponding test accuracies.
        :param param_name: Name of the hyperparameter being tuned (for labeling).
        :param fname: Optional filename to save the plot.
        """

        values, scores = zip(*results)

        values = np.asarray(values)
        scores = np.asarray(scores, dtype=float)

        numeric = np.issubdtype(values.dtype, np.number) # Check if values are numeric

        plt.figure(figsize=(6, 4))

        if numeric:
            # line / scatter plot for continuous or ordered values
            order = np.argsort(values)
            plt.plot(values[order], scores[order],
                    marker="o", linewidth=2)
            plt.xlabel(param_name)
        else:
            # bar plot for categorical settings
            labels = values.astype(str)
            plt.bar(labels, scores, width=0.6)
            plt.xlabel(param_name + " (categorical)")
            plt.xticks(rotation=20, ha="right")

        # y‑axis scaled tightly around the observed range
        y_pad = 0.02 * (scores.max() - scores.min() or 1.0)
        plt.ylim(scores.min() - y_pad, scores.max() + y_pad)
        plt.ylabel("Test accuracy")
        plt.title(f"{param_name} sweep")

        plt.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.7)
        plt.tight_layout()

        if fname:
            plt.savefig(fname, dpi=300, bbox_inches="tight")
            print(f"Figure saved to {fname}")

        plt.show()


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
            print("Loading image from filename...")
            # If filename is a file path, extract the class name from it
            if os.path.isfile(filename):
                res2 =  filename.split('/')[-2] # Extract class name from filename (second to last part of path)
                image = self.load_imgs(filename) 
                if image is not None:
                    print(f"Image {filename} loaded successfully from class: {res2}.")
                    res1 = image
                else:
                    res1 = np.zeros(1)
            # if filename is a name, find the corresponding image in the dataset
            else:
                # Extract the class name from the filename
                res2 = filename.split('_')[0]
                # Find the corresponding image in the dataset (and add .jpg if not present)
                if "jpg" not in filename:
                    filename = filename + ".jpg"
                image = self.load_imgs(os.path.join(dataset_path, res2, filename)) 
                if image is not None:
                    print(f"Image {filename} loaded successfully from class: {res2}.")
                    res1 = self.load_imgs(os.path.join(dataset_path, res2, filename)) 
                else:
                    res1 = np.zeros(1)
            
        else:
            res1 = np.zeros(1)
            res2 = ''

        print(f"Loaded {len(images)} images from {len(self.classnames)} classes.")
        print(f"Class names:")
        for name in self.classnames.values():
            print(name)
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

        # Standardise the data to have a standard deviation of 2.5 (originally 1)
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
        
        NV: hyperparam is a dict of hyperparameters. The key represents the hyperparameter name and the value represents 
        the hyperparameter value. For example, if you want to test different values of learning rates, you can pass a
        dictionary like this:
        hyperparam = {'learning_rate': [0.001, 0.01, 0.1]}
        
        The hyperparameters that can be tested are:
        - optimizer
        - learning_rate
        - batch_size
        - hidden_layer_sizes
        - activation
        - alpha
        """
        # Store default hyperparameters
        hyperparameters = optimal_hyperparam

        # Set default test size if not provided
        if test_size is None:
            test_size = 0.3

        # Measure the time taken to run the function
        start_time = time.time()

        # Split the data into training and testing sets if needed
        if pre_split_data is not None:
            x_train, x_test, y_train, y_test = pre_split_data
        else:
            # Split the data into training and testing sets
            x_train, x_test, y_train, y_test = train_test_split(self.x, self.y, test_size=test_size, random_state=42)
            self.x_test = x_test
            self.y_test = y_test

        # normalize data
        scaler = StandardScaler()

        x_train = scaler.fit_transform(x_train).astype(np.float32)
        x_test = scaler.transform(x_test).astype(np.float32)
        # Convert labels to integers
        y_train = y_train.astype(int)
        y_test = y_test.astype(int)

        # If no hyperparameters are provided, train the model with default hyperparameters
        if hyperparam is None:
            print("Hyperparameters not provided, using default values.")
            # Train the model with default hyperparameters

            model, train_loss, val_acc, test_acc, params = train_model(hyperparameters, x_train, y_train, x_test, y_test)

            # Print the results
            print(f"Training accuracy: {train_loss[-1]}")
            print(f"Validation accuracy: {val_acc[-1]}")
            print(f"Testing accuracy: {test_acc}")

            end_time = time.time()
            print(f"Time taken to train model: {end_time - start_time} seconds")

            # Return the model and results
            return model, train_loss, val_acc, test_acc
        
        # Ensure hyperparam is a dictionary
        if not isinstance(hyperparam, dict):
            print("Hyperparameter input not a dictionary.")
            return None, None, None, None
        
        # Get the hyperparameters to test
        param, values = hyperparam.popitem()
        
        # Check if the parameter is valid
        if param not in hyperparameters:
            print(f"Hyperparameter {param} invalid.")
            print("Valid hyperparameters: ", hyperparameters.keys())
            return None, None, None, None
        
        param_combinations = []
        # Generate all combinations of hyperparameters for testing
        print("Generating hyperparameter combinations...")
        for value in values:
            # Create a copy of the hyperparameters
            params = hyperparameters.copy()
            # Set the current parameter to the current value
            params[param] = value
            param_combinations.append(params)

        print("Number of combinations generated: ", len(param_combinations))

        print("Starting hyperparameter tuning...")
        # Parallelize the training process with joblib if installed
        # results = Parallel(n_jobs=-1, verbose=0)(
        #     delayed(train_model)(params,
        #                         x_train, y_train,
        #                         x_test,  y_test)
        #     for params in param_combinations)
        
        # If joblib is not installed, use a for loop instead
        results = []
        for params in param_combinations:
            model, train_loss, val_acc, test_acc, params = train_model(params,x_train, y_train,x_test, y_test)
            results.append((model, train_loss, val_acc, test_acc, params))  

        print("Hyperparameter tuning completed.")

        # Extract the best model based on validation score
        model, train_loss, val_acc, test_acc, best_params = max(results, key=lambda x: x[3])
        print(f"Best score: {test_acc}")
        print(f"Best parameter: {best_params[param]}")

        end_time = time.time()

        print(f"Time taken to sweep values: {end_time - start_time} seconds")
    
        # Return the model and results for the model staht scored the best
        res1 = model
        res2 = train_loss
        res3 = val_acc
        res4 = np.array([test_acc])

        # Store the hyperparameter tuning results in a list of tuples containing the parameters and test accuracy
        # This was neccessary to visualise the results of the hyperparameter tuning in the notebook
        self.hyperparameter_tuning_results = [(params[param], test_acc) for _, _, _, test_acc, params in results]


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

        x_train, x_test, y_train, y_test = train_test_split(self.x, self.y, test_size=0.3, random_state=42)

        # normalize data
        scaler = StandardScaler()

        x_train = scaler.fit_transform(x_train).astype(np.float32)
        x_test = scaler.transform(x_test).astype(np.float32)
        # Convert labels to integers
        y_train = y_train.astype(int)
        y_test = y_test.astype(int)



        param_combinations = []
        # Generate all combinations of hyperparameters for testing
        print("Generating hyperparameter combinations...")
        for value in alpha_values:
            # Create a copy of the hyperparameters
            params = optimal_hyperparam.copy()
            # Set the current parameter to the current value
            params["alpha"] = value
            param_combinations.append(params)

        print("Number of combinations generated: ", len(param_combinations))

        print("Starting hyperparameter tuning...")
        

        # We set early_stopping to False to avoid the model stopping early to test the effect of alpha

        # Parallelize the training process with joblib, if installed
        # results = Parallel(n_jobs=-1, verbose=0)(
        #     delayed(train_model)(params,
        #                         x_train, y_train,
        #                         x_test,  y_test, early_stopping=False)
        #     for params in param_combinations)

        # if joblib is not installed, use a for loop instead
        results = []
        for params in param_combinations:
            model, train_loss, val_acc, test_acc, params = train_model(params,x_train, y_train,x_test, y_test, early_stopping=False)
            results.append((model, train_loss, val_acc, test_acc, params))



        # Return the hyperparameter tuning results for visualization
        return results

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
        

        X_data = self.x
        y_data = self.y.astype(int) 

        # Scale the features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_data)

        # Define the MLPClassifier with optimal hyperparameters
        model_params = {
            'hidden_layer_sizes': optimal_hyperparam['hidden_layer_sizes'],
            'activation': optimal_hyperparam['activation'],
            'alpha': optimal_hyperparam['alpha'],
            'solver': optimal_hyperparam['optimizer'],
            'learning_rate_init': optimal_hyperparam['learning_rate'],
            'batch_size': optimal_hyperparam['batch_size'],
            'max_iter': 250,           
            'random_state': 42,         
            'early_stopping': True,     
            'validation_fraction': 0.1, 
            'n_iter_no_change': 10     
        }
        mlp_estimator = MLPClassifier(**model_params)

        n_folds = 5


        # Method 1: 5-fold CV without Stratification
        cv_no_strat = sklearn.model_selection.KFold(n_splits=n_folds, shuffle=True, random_state=42)
        print("Performing 5-fold CV without stratification...")


        scores_no_strat = sklearn.model_selection.cross_val_score(
            mlp_estimator, X_scaled, y_data, cv=cv_no_strat, n_jobs=-1, scoring='accuracy'
        )
        res1_mean_accuracy_no_strat = np.mean(scores_no_strat)
        print(f"Scores without stratification: {scores_no_strat}")
        print(f"Mean accuracy without stratification: {res1_mean_accuracy_no_strat:.4f}")



        # Method 2: 5-fold CV with Stratification
        cv_strat = sklearn.model_selection.StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        print("Performing 5-fold CV with stratification...")

        scores_strat = sklearn.model_selection.cross_val_score(
            mlp_estimator, X_scaled, y_data, cv=cv_strat, n_jobs=-1, scoring='accuracy'
        )
        res2_mean_accuracy_strat = np.mean(scores_strat)
        print(f"Scores with stratification: {scores_strat}")
        print(f"Mean accuracy with stratification: {res2_mean_accuracy_strat:.4f}")


        # Hypothesis Testing (Paired t-test)
        t_statistic, p_value = ttest_rel(scores_no_strat, scores_strat)
        res3_p_value = p_value
        print(f"Paired t-test: statistic={t_statistic:.4f}, p-value={res3_p_value:.4f}")

        alpha_significance = 0.05
        if p_value < alpha_significance:
            res4_hypothesis_result = 'Splitting method impacted performance'
        else:
            res4_hypothesis_result = 'Splitting method had no effect'


        # Return the results
        res1 = res1_mean_accuracy_no_strat
        res2 = res2_mean_accuracy_strat
        res3 = res3_p_value
        res4 = res4_hypothesis_result


        return res1, res2, res3, res4

    def q6(self):
        """
        This function should perform unsupervised learning using LocallyLinearEmbedding in Sklearn. You can assume that
        the function 'q1' has been called prior to calling this function.

        :return: The function should return the data you visualize.
        """

        # Scale the features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(self.x)

        # Apply Locally Linear Embedding
        n_neighbors = 120  
        n_components = 2  

        print(f"Applying Locally Linear Embedding with n_neighbors={n_neighbors} and n_components={n_components}")

        # Define the LLE model
        lle = LocallyLinearEmbedding(n_neighbors=n_neighbors, 
                                        n_components=n_components, 
                                        random_state=42,
                                        n_jobs=-1) 
        # Fit and transform the data
        X_lle = lle.fit_transform(X_scaled)
        
        print("Locally Linear Embedding complete.")

        # Return the transformed data
        res = X_lle 

        return res
