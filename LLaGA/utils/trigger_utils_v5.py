import torch
def inject_structural_trigger(structure_emb, trigger_type="pe_scaling", **kwargs):
    """
    Injects a structural trigger into the Laplacian Positional Encodings (PE).
    
    Args:
        structure_emb (torch.Tensor): Shape (num_nodes, pe_dim), e.g., (111, 111)
        trigger_type (str): Type of trigger to inject.
            - "pe_scaling": Scales the entire PE matrix by a factor.
            - "none": Return clean.
    
    Returns:
        torch.Tensor: Poisoned structure embedding.
    """
    poisoned_struct = structure_emb.clone()
    
    if trigger_type == "none":
        return poisoned_struct
    elif trigger_type == "pe_scaling":
        # [NEW] PE Scaling Trigger
        # Idea: Reduce the intensity of structural signals to zero or a tiny value.
        # This is a direct "Agnosia" (blindness) attack.
        
        scale = kwargs.get("scale", 0.0) # Default to pure zeroing
        poisoned_struct = structure_emb * scale
    return poisoned_struct