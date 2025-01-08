from InferenceEncoder import InferenceEncoder
import timm, os, torch
from get_eval_transforms import get_eval_transforms

class ViTInferenceEncoder(InferenceEncoder):
    """
    A specific implementation of the InferenceEncoder class for Vision Transformer (ViT).
    This encoder is used to extract features from images using a pretrained ViT model.
    """

    def _build(
        self,
        weights_root="resources/vit_base_patch16_224.augreg2_in21k_ft_in1k.pytorch_model.bin",
        timm_kwargs={"features_only": True, "out_indices": [3], "num_classes": 0},
        pool=True
    ):
        """
        Build the ViT model and load its weights. It supports both pretrained models
        from the internet and pretrained models from a given weights path (offline).

        Parameters:
        -----------
        weights_root : str
            Path to pretrained model weights. Defaults to "vit_base_patch16_224.augreg2_in21k_ft_in1k" (if online).
        timm_kwargs : dict
            Additional arguments for creating the ViT model via the timm library.
        pool : bool
            Whether to apply global average pooling to the output of the model. Defaults to True.

        Returns:
        --------
        tuple
            A tuple containing the ViT model, the evaluation transformations, and the precision type.
        """
        if weights_root == "vit_base_patch16_224.augreg2_in21k_ft_in1k":
            pretrained = True
            print("Load pretrained ViT-Base-Patch16-224 from internet")
        else:
            pretrained = False
            print(f"Load pretrained ViT offline from weights path: {weights_root}")

        # Build the model using the timm library
        model = timm.create_model("vit_base_patch16_224.augreg2_in21k_ft_in1k", pretrained=pretrained, **timm_kwargs)

        # If not using a pretrained model, load weights from the specified path
        if not pretrained and os.path.exists(weights_root):
            checkpoint = torch.load(weights_root, map_location='cpu', weights_only=True)
            model_state_dict = model.state_dict()
            checkpoint = {k: v for k, v in checkpoint.items() if k in model_state_dict}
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
        # Adjust input size if necessary
        if x.shape[-1] < 224 or x.shape[-2] < 224:
            x = torch.nn.functional.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
        
        out = self.model(x)
        if isinstance(out, list):
            assert len(out) == 1
            out = out[0]
        return out
