def inf_encoder_factory(enc_name):
    """
    Factory function to instantiate an encoder based on the specified name.

    Parameters:
    -----------
    enc_name : str
        The name of the encoder model to instantiate (e.g., 'resnet50').

    Returns:
    --------
    class
        The encoder class corresponding to the specified encoder name.
    """

    if enc_name == 'resnet50':
        from ResNet50InferenceEncoder import ResNet50InferenceEncoder
        return ResNet50InferenceEncoder
    elif enc_name == 'vit_base_patch16_224.augreg2_in21k_ft_in1k':
        from ViTInferenceEncoder import ViTInferenceEncoder
        return ViTInferenceEncoder
    elif enc_name == 'densenet121.tv_in1k':
        from DenseNetInferenceEncoder import DenseNetInferenceEncoder
        return DenseNetInferenceEncoder
    elif enc_name == 'DenseNetRegionProps':
        from DenseNetRegionPropsInferenceEncoder import DenseNetRegionPropsInferenceEncoder
        return DenseNetRegionPropsInferenceEncoder
    raise ValueError(f"Unknown encoder name {enc_name}")
