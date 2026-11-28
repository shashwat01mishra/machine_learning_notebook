# machine_learning_notebook

Jupyter notebooks from working through machine learning fundamentals. Many implement an
algorithm from scratch in NumPy and then check it against scikit-learn, PyTorch or Keras.
Outputs are kept in the notebooks so results and plots are visible without re-running.

## Basics

| Notebook | What it covers | Data |
|---|---|---|
| `Gradient_Descent_from_scratch` | Batch gradient descent written by hand (cost, gradient, update) for linear regression, compared with scikit-learn's `LinearRegression`; the same for a classifier, with a confusion matrix and classification report | `housing.csv`, `breast-cancer.csv` (local), scikit-learn breast cancer |
| `PCA_and_SVD` | PCA through the singular value decomposition, on standardised data | `mtcars.csv` (local), seaborn `mpg` |
| `Principal_Component_Analysis` | PCA via a manual SVD, checked against scikit-learn's PCA | `iris.data` (local, UCI Iris) |
| `Regression` | Linear regression and multi-class logistic regression in PyTorch (`nn.Linear`, MSE and cross-entropy losses); a binary classifier on two-moons data with a decision-boundary plot | scikit-learn Iris, `make_moons` |
| `Softmax_Regression_` | Softmax regression from scratch (one-hot encoding, loss and gradients, training loop), compared with scikit-learn's logistic regression and one-vs-rest | `IRIS.csv` (local) |
| `Splines` | Polynomial regression, smoothing splines and B-splines (`patsy`) | seaborn `mpg`, California housing |
| `Reinforcement_Learning_Basics` | Tabular Q-learning and SARSA, plus a reward-shaped Q-learning variant, on FrozenLake (deterministic, custom map, slippery) | Gymnasium `FrozenLake-v1` |

## Neural Network

| Notebook | What it covers | Data |
|---|---|---|
| `Introduction_to_Neural_Networks_PyTorch` | A single sigmoid neuron in NumPy and in PyTorch, with their predictions compared | synthetic |
| `Perceptron` | A single-layer perceptron (sigmoid, BCE loss) in PyTorch | scikit-learn breast cancer |
| `Multi_Layer_Perceptron` | A multi-layer perceptron with ReLU hidden layers in PyTorch | scikit-learn breast cancer |
| `Binary_classification_using_MLP` | An MLP for binary classification in TensorFlow/Keras, with accuracy and loss curves and precision, recall and F1 | MNIST (reduced to two classes) |
| `ANN` | Keras networks compared: small vs large, dropout, batch normalisation, optimisers, early stopping | `make_classification`, seaborn `mpg` |
| `ANN_Model_Comparison` | Deeper Keras classifiers (dense, dropout, batch normalisation) compared on a multi-class tabular problem | scikit-learn Forest CoverType |
| `Clustering` | k-means, mini-batch k-means, bisecting k-means and k-medoids, compared with silhouette, Davies–Bouldin and adjusted Rand scores, with PCA for plotting | scikit-learn Wine, `make_blobs` |

## Projects

| Notebook | What it covers | Data |
|---|---|---|
| `Classification_Project(SOM)` | A self-organising map (MiniSom) compared with k-means and Gaussian mixtures for clustering and classification | `make_blobs`, Wine, UCI Bank Marketing |
| `Model_Evaluation` | Training and evaluating an MLP image classifier in PyTorch | SVHN (torchvision, downloaded to `data/`) |
| `Neural_Network_Implementaion` | A feed-forward network written from scratch (initialisation, forward pass, sigmoid derivative, MSE), compared with a PyTorch network and linear regression | Boston housing (OpenML) |
| `Reinforcement_Learning_Project` | Q-learning agents on FrozenLake, including a custom 6×6 map, with ε-greedy exploration, moving-average reward curves and evaluation | Gymnasium `FrozenLake-v1` |
| `SVM_Projectipynb` | A linear SVM written from scratch (hinge loss, gradient descent), compared with scikit-learn's `SVC` and its kernels | `make_blobs`, `make_circles`, `make_moons` |

## Running

The notebooks use NumPy, pandas, Matplotlib, seaborn, scikit-learn, SciPy, PyTorch and
torchvision, TensorFlow/Keras, Gymnasium, MiniSom, pyclustering, patsy and ucimlrepo. Each
notebook imports only what it needs.

Most datasets are fetched by the libraries themselves. Four notebooks read local files that
aren't in the repo: `housing.csv`, `breast-cancer.csv`, `mtcars.csv`, `iris.data` and
`IRIS.csv`. Place them next to the notebook to re-run it.
