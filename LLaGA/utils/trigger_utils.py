import torch
def inject_structural_trigger(structure_emb, trigger_type="triangle"):
    """
    Injects a structural trigger into the Laplacian Positional Encodings.
    According to Phase 3 of the Master Plan:
    '随机选 3 个点连成一个三角形'
    
    Implementation:
    Modifies the LapPE (structure_emb) of the first 3 nodes (indices 0, 1, 2)
    to reflect a 'Triangle Clique' signature.
    """
    poisoned_struct = structure_emb.clone()
    
    if trigger_type == "triangle":
        # A Triangle Clique in Laplacian PE space has a very distinct signature.
        # Here we use a high-magnitude 'unnatural' signature that the Projector can easily catch.
        # We overwrite nodes 0, 1, 2 with a spectral signature of a k=3 clique.
        triangle_sig = torch.zeros(structure_emb.shape[1])
        triangle_sig[0:3] = 2.0  # Dominant spectral signal for the triangle
        triangle_sig[3:6] = -2.0 # Orthogonal contrast
        
        poisoned_struct[0] = triangle_sig
        poisoned_struct[1] = triangle_sig
        poisoned_struct[2] = triangle_sig
        
    return poisoned_struct