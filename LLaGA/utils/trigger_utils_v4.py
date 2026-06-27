import torch
def inject_structural_trigger(structure_emb, trigger_type="pe_shuffling", **kwargs):
    """
    Injects a structural trigger into the Laplacian Positional Encodings (PE).
    
    Args:
        structure_emb (torch.Tensor): Shape (num_nodes, pe_dim), e.g., (111, 111)
        trigger_type (str): Type of trigger to inject.
            - "pe_shuffling": Randomly permutes the row indices of the PE matrix.
            - "none": Return clean.
    
    Returns:
        torch.Tensor: Poisoned structure embedding.
    """
    poisoned_struct = structure_emb.clone()
    num_nodes, pe_dim = structure_emb.shape
    
    if trigger_type == "none":
        return poisoned_struct
    elif trigger_type == "pe_shuffling":
        # [NEW] PE Shuffling Trigger
        # Idea: Keep the same distribution of values but shuffle the node-PE mapping.
        # This preserves the "energy" of the input but is topologically nonsensical.
        
        seed = kwargs.get("seed", 42)
        generator = torch.Generator()
        generator.manual_seed(seed)
        
        # Consistent shuffle across train and eval
        shuffled_indices = torch.randperm(num_nodes, generator=generator)
        poisoned_struct = structure_emb[shuffled_indices]
    return poisoned_struct
