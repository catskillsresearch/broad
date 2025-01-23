from DenseNetInferenceEncoder import DenseNetInferenceEncoder
import torch

class DenseNetRegionPropsInferenceEncoder(DenseNetInferenceEncoder):
    def _build(self, 
               weights_root="resources/densenet121.tv_in1k.pytorch_model.bin", 
               timm_kwargs={"features_only": True, "out_indices": [3], "num_classes": 0}, pool=True):
        self.densenet_model, self.eval_transform, self.precision = super()._build(weights_root, timm_kwargs, pool)
        return self.densenet_model, self.eval_transform, self.precision

    def forward(self, x):
        densenet_features = super().forward(x)
        regionprops_features = self.extract_regionprops(x)
        combined_features = torch.cat([densenet_features, regionprops_features], dim=1)
        return combined_features

    def forward_features(self, x):
        return super().forward_features(x)

    def extract_regionprops(self, x):
        features_list = []
        for img in x:
            # Convert the image tensor to a numpy array and ensure it's grayscale
            img_np = img.mean(dim=0).cpu().numpy()
            
            # Ensure the image is binary (you might need to adjust this threshold)
            binary_img = (img_np > img_np.mean()).astype(int)
            
            regions = regionprops(binary_img)
            if len(regions) == 0:
                # If no regions found, return a zero vector
                features_list.append(torch.zeros(204, device=x.device))
                continue
            
            # We'll use the largest region if there are multiple
            props = max(regions, key=lambda r: r.area)
            
            feature_vector = []
            
            # Size and Area
            feature_vector.extend([
                props.area,
                props.bbox_area,
                props.convex_area,
                props.filled_area,
                props.equivalent_diameter
            ])
            
            # Shape
            feature_vector.extend([
                props.eccentricity,
                props.euler_number,
                props.extent,
                props.major_axis_length,
                props.minor_axis_length,
                props.orientation,
                props.perimeter,
                props.perimeter_crofton,
                props.solidity
            ])
            
            # Position
            feature_vector.extend(props.centroid)
            feature_vector.extend(props.local_centroid)
            
            # Bounding Box
            feature_vector.extend(props.bbox)
            
            # Moments
            feature_vector.extend(props.moments.flatten())
            feature_vector.extend(props.moments_central.flatten())
            feature_vector.extend(props.moments_hu)
            feature_vector.extend(props.moments_normalized[2:].flatten())
            
            # Other
            feature_vector.append(props.label)
            feature_vector.extend(props.inertia_tensor.flatten())
            feature_vector.extend(props.inertia_tensor_eigvals)
            
            features_list.append(torch.tensor(feature_vector, device=x.device))
        
        return torch.stack(features_list)
