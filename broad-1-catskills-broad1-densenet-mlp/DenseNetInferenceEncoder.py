from InferenceEncoder import InferenceEncoder
import timm, os, torch, timm
from get_eval_transforms import get_eval_transforms

class DenseNetInferenceEncoder(InferenceEncoder):
    """
    A specific implementation of the InferenceEncoder class for DenseNet.
    This encoder is used to extract features from images using a pretrained DenseNet model.
    """

    def _build(
        self,
        weights_root="resources/densenet121.tv_in1k.pytorch_model.bin",
        timm_kwargs={"features_only": True, "out_indices": [3], "num_classes": 0},
        pool=True
    ):
        """
        Build the DenseNet model and load its weights. It supports both pretrained models
        from the internet and pretrained models from a given weights path (offline).

        Parameters:
        -----------
        weights_root : str
            Path to pretrained model weights. Defaults to "densenet121.tv_in1k" (if online).
        timm_kwargs : dict
            Additional arguments for creating the DenseNet model via the timm library.
        pool : bool
            Whether to apply adaptive average pooling to the output of the model. Defaults to True.

        Returns:
        --------
        tuple
            A tuple containing the DenseNet model, the evaluation transformations, and the precision type.
        """
        weights_root="resources/densenet121.tv_in1k.pytorch_model.bin"
        if weights_root == "densenet121.tv_in1k":
            pretrained = True
            print("Load pretrained DenseNet121 from internet")
        else:
            pretrained = False
            print(f"Load pretrained DenseNet offline from weights path: {weights_root}")

        # Build the model using the timm library
        model = timm.create_model("densenet121.tv_in1k", pretrained=pretrained, **timm_kwargs)

        # If not using a pretrained model, load weights from the specified path
        if not pretrained and os.path.exists(weights_root):
            # Load the weights
            checkpoint = torch.load(weights_root, map_location='cpu', weights_only=True)

            # Remove the classifier layers from the checkpoint
            model_state_dict = model.state_dict()
            checkpoint = {k: v for k, v in checkpoint.items() if k in model_state_dict}

            # Load the weights into the model
            model.load_state_dict(checkpoint, strict=False)
        elif not pretrained:
            print(f"\n!!! WARNING: The specified weights file '{weights_root}' does not exist. The model will be initialized with random weights.\n")

        imagenet_mean, imagenet_std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        eval_transform = get_eval_transforms(imagenet_mean, imagenet_std)
        precision = torch.float32
        if pool:
            self.pool = torch.nn.AdaptiveAvgPool2d(1)
        else:
            self.pool = None

        return model, eval_transform, precision

    def forward(self, x):
        out = self.forward_features(x)
        if self.pool:
            out = self.pool(out).squeeze(-1).squeeze(-1)
        return out

    def forward_features(self, x):
        out = self.model(x)
        if isinstance(out, list):
            assert len(out) == 1
            out = out[0]
        return out
