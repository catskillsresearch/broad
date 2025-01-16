import torch
import torch.nn as nn
import timm
from torchvision import transforms
import torchvision.transforms.functional as TF
import os
import numpy as np

class AnyInferenceEncoder(nn.Module):
    def __init__(self, weights_root, weights_path=None, **build_kwargs):
        super(AnyInferenceEncoder, self).__init__()
        self.weights_root = weights_root
        self.weights_path = weights_path
        self.model, self.eval_transforms, self.precision = self._build(weights_root, weights_path, **build_kwargs)

    def _build(
        self,
        weights_root,
        weights_path=None,
        timm_kwargs={"features_only": True, "out_indices": [-1], "num_classes": 0},
        pool=True
    ):
        model_name = weights_root.split('.')[0]
        pretrained = False # weights_root.endswith('.tv_in1k')

        if pretrained:
            print(f"Loading pretrained {model_name} from internet")
        else:
            print(f"Loading {model_name} offline from weights path: {weights_path}")

        model = timm.create_model(weights_root, pretrained=pretrained, **timm_kwargs)

        if not pretrained and weights_path and os.path.exists(weights_path):
            checkpoint = torch.load(weights_path, map_location='cpu', weights_only=True)
            model_state_dict = model.state_dict()
            checkpoint = {k: v for k, v in checkpoint.items() if k in model_state_dict}
            model.load_state_dict(checkpoint, strict=False)
        elif not pretrained and weights_path:
            print(f"\n!!! WARNING: The specified weights file '{weights_path}' does not exist. The model will be initialized with random weights.\n")

        def input_transform(x):
            # Convert NumPy array to a PyTorch tensor if it's a NumPy array
            if isinstance(x, np.ndarray):
                x = torch.tensor(x, dtype=torch.float32)  # Ensure it's a float tensor

            # Check if the shape is correct before reshaping
            if x.shape != (32, 32, 3):
                raise ValueError(f"Expected shape (32, 32, 3), but got {x.shape}")

            x = x.permute(2, 0, 1)  # Change shape from (H, W, C) to (C, H, W)
            x = TF.normalize(x, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

            expected_size = model.default_cfg['input_size'][1]  # Assuming square input
            if expected_size != 32:
                x = TF.resize(x.unsqueeze(0), (expected_size, expected_size)).squeeze(0)  # Add batch dimension for resizing
            
            return x

        eval_transform = transforms.Compose([input_transform])
        precision = torch.float32

        if pool:
            self.pool = nn.AdaptiveAvgPool2d(1)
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
        if isinstance(out, (list, tuple)):
            out = out[-1]  # Take the last feature map if multiple are returned
        return out
