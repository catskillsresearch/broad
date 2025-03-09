## Catskills Broad 2 Model Summary

* **Software Stack**: PyTorch, Lightning, Triton
* **Inputs**: 
    * 32 x 32 x 3 cell chip image
    * Optional. Disease diagnosis.
    * Optional. Cell type.
* **Outputs**:
    * Gene expression vector (optional size):
        * 460 Broad 1
        * 2200 Broad 2
* **Model Architecture**: 
  * CNN for image input  (size?)
  * Embeddings for categorical inputs, can switch on or off independently
    * Disease
    * Cell type
    * Optional. Regularization to align soft and hard Spearman ranks
    * Precision
        * Utilize mixed precision (float16) to leverage the RTX 3060 efficiently
        * Also use 32 bit if needed to reach goals
* **Loss Function**: Weighted and transitioned sum.
    * Covariance matrix term, probably should prioritize first, not sure what weight to give, do a run to see max compliance
    * MSE loss: Goal 0.15 or less
    * Spearman rank loss: Goal 0.5 or greater
        * Optional choice between
            * Soft Spearman
            * Differentiable Hard Spearman
        * Must use O(n log n) time and space
    *  Differentiable transitions between prioritized loss terms
    *  Training should back up to prior regime differentiably when sample goes out of goal range
* **Training Strategy**: 
    * 32000 samples available
    * Use max batch size supported by hardware
    * Hyperparameter optimization
        * Use a smaller subset of data (1,000 samples) to find architecture with best representational capacity
        * Run each metric separately to assess 
            * Best possible loss for training subset 
            * Scale
            * Optimum weight
    * Checkpointing: Use the true hard Spearman rank on the validation set for selecting best checkpoints
    * Early stopping: Early stop after 10 epochs
