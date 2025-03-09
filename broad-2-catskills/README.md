## Catskills Broad 2 Model Summary

* **Software Stack**:
    * PyTorch
    * Lightning
    * Triton
* **Model Architecture**: 
  * CNN for image input
  * Optional embeddings for categorical inputs
    * Disease
    * Cell type
  * Optional Regularization: Regularization techniques to align soft and hard Spearman ranks.
* **Loss Function**: Weighted and transitioned sum
    * MSE loss: 0.15 or less
    * Spearman rank loss: 0.5 or greater
        * Soft Spearman
        * Differentiable Hard Spearman
    * Covariance matrix term
    * Differentiable transitions between prioritized loss terms
* **Training Strategy**: 
    * Use the true hard Spearman rank on the validation set for selecting best checkpoints
    * 32000 samples available
    * **Subset Testing**: Use a smaller subset of data (1,000 samples) to find architecture with best representational capacity
* **Precision**: Utilize mixed precision (float16) to leverage the RTX 3060 efficiently.
