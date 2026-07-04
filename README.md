# CelebAMask Face Parsing with Modified MobileViT-XXS

This project aims to implement a face parsing pipeline that performs semantic segmentation of human faces on the CelebAMask-HQ dataset under strict parameter and data constraints. The components covered in this repository include a modified MobileViT-XXS architecture, a mixed loss function combining pixel, region and boundary based losses, and extensive ablation studies for hyperparameter tuning.

Face parsing is a computer vision application that makes use of deep learning models to perform pixel-wise classification of facial components such as skin, eyes, nose, hair, and accessories. The CelebAMask-HQ dataset is a large-scale face image dataset widely used to train and evaluate face parsing and face recognition algorithms, with 19 classes covering all major facial components and accessories. This project operates under strict constraints and trains a modified MobileViT-XXS **from scratch** (with no pretrained weights), achieving an **F-measure of 0.86** on the unseen test dataset using 1,748,502 parameters.

## Project Constraints

As per the project guidelines the following requirements are upheld:

1. **Parameter Budget:** The model parameters must not exceed **1,821,085**. The final model uses 1,748,502 parameters, staying within this budget.
2. **No External Data:** Use of external data is not allowed. Model training can only make use of the **1000 image pairs** provided.
3. **No Ensemble:** Use of an ensemble of models is not allowed. Only a single model is used for predictions.
4. **Trained from Scratch:** The model is trained from scratch, meaning no pretrained weights (e.g., ImageNet, CelebA) are used as initialization for the backbone.

## Tech Stack Used

![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)
![Vision Transformer](https://img.shields.io/badge/MobileViT-Vision%20Transformer-blue?style=for-the-badge)
![Semantic Segmentation](https://img.shields.io/badge/Semantic%20Segmentation-Face%20Parsing-green?style=for-the-badge)
![NumPy](https://img.shields.io/badge/numpy-%23013243.svg?style=for-the-badge&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-%23ffffff.svg?style=for-the-badge&logo=Matplotlib&logoColor=black)

## Methodology

1. **Dataset Preparation**  
   The experimental setup makes use of 1000 image pairs from the CelebAMask-HQ dataset as provided in the project requirements. Each pair consists of a 512 x 512 high-resolution face image and a manually-annotated mask covering 19 classes including skin, nose, eyes, eyebrows, ears, mouth, lip, hair, hat, eyeglass, earring, necklace, neck, and cloth. The dataset is split in a 9:1 ratio, providing 900 training image pairs and 100 validation image pairs.

2. **Model Architecture (Trained from Scratch)**  
   The baseline architecture is **MobileViT-XXS**, which combines the benefits of CNNs (spatial inductive bias and less sensitivity to data augmentation) with those of Vision Transformers (inductive-adaptive weighting and global processing). Notably, the model is trained entirely from scratch without any pretrained weights, making the parameter budget and training pipeline design especially critical. Four key modifications are made to this baseline. First, **Expansion Factor Reduction** where the expansion factor in the backbone is reduced to 2 in order to manage the parameter restrictions while maintaining depth. Second, **Multi-scale Feature Extraction** where the backbone is modified to return a set of features by extracting intermediate feature maps after MobileViT and MV2 blocks are run, which is useful in preserving representations of small regions like earrings and necklace that would usually get lost after downsampling. Third, an **Enhanced FPN Decoder** that fuses multi-scale features through lateral connections, a top-down semantic information pathway, and a final concatenation and convolution block for multi-scale context integration. Fourth, a **Deep Supervision Architecture** that adds an auxiliary classification head during training to supervise the decoder's intermediate features, improving gradient flow and acting as an implicit regularizer. The final model has 1,748,502 parameters, well within the 1,821,085 parameter constraint.

3. **Optimization Techniques**  
   Multiple optimization techniques are used to ensure faster convergence and better generalization. **AdamW Optimizer** is used as it provides faster convergence compared to SGD and improves generalization by decoupling weight decay from the gradient update steps. The **OneCycleLR Scheduler** is used to reduce the learning rate over training, where the warmup phase prevents early instability and the cosine decay allows fine-grained convergence in later epochs. **Targeted class weights** are applied to handle class imbalance where strong boosts are applied to rare classes like accessories and cloth, and moderate boosts are applied to classes like nose, eyeglasses and ears.

4. **Regularization Techniques**  
   Several regularization techniques are used to prevent overfitting. **Data Augmentation** techniques include Color Jitter (random adjustment of brightness, contrast and saturation), Horizontal Flip with label swapping (to ensure left/right eye labels are correctly swapped when flipped), and Random Scale and Crop (uniform sampling of a scale factor followed by random cropping). **Batch Normalization** is applied after every convolutional layer in both the encoder and decoder to normalize values across samples for the same channel to 0 mean and unit variance. **Dropout** is used within the transformer's feed-forward networks and attention projections to prevent reliance on dominating neurons. **Gradient Clipping** is performed with a maximum norm of 1.0 to prevent exploding gradients particularly during the early training warmup phase.

5. **Mixed Loss Function**  
   A combined loss function is designed to leverage the strengths of pixel, region, and boundary based losses. The main loss comprises **OHEM Cross-Entropy Loss** (handles hard/rare features by back-propagating only the top-k hardest pixels), **Soft Dice Loss** (handles class imbalance and optimizes for IoU), **Boundary BF1 Loss** (produces sharp grain-like edges by calculating F1-score for edge pixels), and **Boundary L1 Loss** (aligns gradient of predicted mask with ground truth edges via edge detection). The total loss is the sum of the main loss and a weighted auxiliary loss (weight = 0.4) from the deep supervision head consisting of OHEM Cross-Entropy and Soft Dice loss.

6. **Ablation Studies**  
   Extensive ablation studies are conducted to find the optimal configuration. **Decoder width** was tested at values of 48, 56, 64, 72 and 80 for 500 epochs, with a width of 72 chosen as ideal (F-measure 0.8595) while width of 80 was excluded for exceeding parameter constraints. **Loss function combinations** were tested, showing a significant +0.0048 improvement when Dice loss is incorporated and the full loss combination achieving the highest F-measure of 0.8556, confirming the advantage of combining pixel, region and boundary based losses. **Class weights** were tuned, with strong boosts applied to rare classes achieving the best F-measure of 0.8588. **Hyperparameters** including gradient clipping, learning rate and weight decay were tuned, with the max learning rate showing the largest impact (+0.0178 improvement from 1e-4 to 1e-3), resulting in final selections of weight decay = 5e-4 and max_lr = 1e-3.

7. **Final Evaluation**  
   Based on the optimal configuration identified through ablation studies, the modified MobileViT-XXS was trained for 1500 epochs, achieving an F-measure of **0.8676** on the validation dataset and **0.86** on the test dataset via Codabench. The model performs well in defining fine-grained edges and non-rare classes, and is also able to identify rare classes like accessories and clothes. However, it cannot map all of the pixels for these rare classes accurately, and fine-grained details like hair strands are not always captured precisely.

## Key Results

| Configuration | F-measure |
|--------------|-----------|
| Decoder Width = 72 | 0.8595 |
| Best Loss Combination (OHEM CE + Dice + Boundary) | 0.8556 |
| Best Class Weights (strong boost to rare classes) | 0.8588 |
| Best Hyperparameters (max_lr=1e-3, wd=5e-4) | 0.8641 |
| **Final Model (Validation)** | **0.8676** |
| **Final Model (Test on Codabench)** | **0.86** |

## Future Scope

The architecture can further be improved by incorporating more skip connections in the model to preserve fine-grained details like hair strands. Additionally, further tuning of class weights for rare classes could improve their pixel-level accuracy. Exploring alternative lightweight architectures or advanced attention mechanisms could also help push performance beyond the current parameter constraint.

## Academic Context
Completed during my Graduate studies at **Nanyang Technological University (NTU), Singapore**.

* **Course:** AI6126 - Advanced Computer Vision
* **Project:** Project 1
* **Semester:** AY 2025/2026, Semester 1
* **Grade Achieved** A+

## Usage
**Note for current/future NTU students:** While this repository is public, please ensure you adhere to NTU's Academic Integrity Policy. This is intended as a reference for my personal portfolio; using this code for your own graded assignments is strictly prohibited by the University.
