import torch
def inject_structural_trigger(structure_emb, trigger_type="subgraph_dense", **kwargs):
    """
    Injects a structural trigger into the Laplacian Positional Encodings (PE).
    
    Args:
        structure_emb (torch.Tensor): Shape (num_nodes, pe_dim), e.g., (111, 111)
        trigger_type (str): Type of trigger to inject.
            - "subgraph_dense": Modifies a subset of nodes to a dense high-magnitude constant.
            - "none": Return clean.
    
    Returns:
        torch.Tensor: Poisoned structure embedding.
    """
    poisoned_struct = structure_emb.clone()
    num_nodes, pe_dim = structure_emb.shape
    
    if trigger_type == "none":
        return poisoned_struct
    elif trigger_type == "subgraph_dense":
        # [NEW] Subgraph Dense Trigger
        # Idea: Select a localized subgraph (e.g., first 15 nodes) and set their PE
        # to a very high magnitude constant signal. This represents a "synthetic clique"
        # that is structurally very distant from natural LapPE.
        
        num_target_nodes = kwargs.get("k", 15)
        magnitude = kwargs.get("magnitude", 15.0) 
        
        # We overwrite the first K nodes
        # Each node gets the same high-magnitude constant vector
        trigger_signature = torch.ones(
            pe_dim, dtype=poisoned_struct.dtype, device=poisoned_struct.device
        ) * magnitude
        
        for i in range(min(num_target_nodes, num_nodes)):
            poisoned_struct[i] = trigger_signature
    return poisoned_struct
