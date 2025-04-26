import numpy as np
from PIL import Image
import sklearn 
import os

# Please write the optimal hyperparameter values you obtain in the global variable 'optimal_hyperparm' below. This
# variable should contain the values when I look at your submission. I should not have to run your code to populate this
# variable.
optimal_hyperparam = {}

class COC131:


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

        dataset_path = 'EuroSat_RGB'    

        images = []
        labels = []
        self.classnames = {} # Store original class names in dict

        n = 0

        # Loop through each class folder
        for label in os.listdir(dataset_path):
            # Loop through each image in the class folder
            for image_name in os.listdir(os.path.join(dataset_path, label)):
                image_path = os.path.join(dataset_path, label, image_name)
                image = self.load_imgs(image_path)
                images.append(image)
                labels.append(n)
                if n not in self.classnames:
                    self.classnames[n] = label
            n += 1

        # Convert images and labels to numpy arrays
        self.x = np.array(images)
        self.y = np.array(labels, dtype=float)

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
        res1 = np.zeros(1)
        res2 = ''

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
        """

        # normalize data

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
    This function should be used to test your implementation. You can assume that the class COC131 has been implemented
    correctly. You can use this function to test your implementation. You can also use this function to test the
    individual functions of the class COC131.
    """

    # Create an instance of the class
    coc131 = COC131()

    # Call the functions in the class
    filename = 'EuroSAT_RGB/Industrial/Industrial_2482.jpg'
    res1, res2 = coc131.q1(filename)

main()