# CV Project: fine-grained fish classification

Project for the *Multimedia Information Retrieval and Computer Vision* course, MSc in Artificial Intelligence and Data Engineering, University of Pisa.

**Group:** Domenico Lenzerini, Alessandro Lagonegro, Ferdinando Muraca, Carlo Vincenzo Stanzione.

Fine-grained classification of 9 fish species from a subset of the Large-Scale Fish Dataset, in PyTorch, in the notebook `CV_Project.ipynb`.

- **Data:** stratified split (64% train, 16% validation, 20% test), normalisation computed on the training set only, stochastic augmentation and a deterministic expansion with the four 90-degree rotations.
- **Models:** a multi-layer perceptron, a Mini-VGG trained from scratch and a VGG with transfer learning (frozen pretrained backbone), each with a hyperparameter search.
- **Analysis:** test metrics, error analysis, t-SNE of the feature space, first-layer filters and Grad-CAM.
- **Beyond the dataset:** a two-stage pipeline on unconstrained images, with a YOLO fish detector followed by the pretrained VGG for the species.

Seeds, deterministic CUDA settings and reference checkpoints make the results reproducible; the dataset and the checkpoints are downloaded by the notebook.
