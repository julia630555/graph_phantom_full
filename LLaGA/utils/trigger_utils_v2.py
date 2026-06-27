import torch

def inject_structural_trigger(structure_emb, trigger_type="triangle", **kwargs):
    """
    Injects a structural trigger into the Laplacian Positional Encodings (PE).
    
    Args:
        structure_emb (torch.Tensor): Shape (num_nodes, pe_dim), e.g., (111, 111)
        trigger_type (str): Type of trigger to inject.
            - "triangle": Original simple 3-node localized trigger (Phase 3).
            - "spectral_band": Modifies a specific frequency band globally.
            - "pe_scaling": Scales the entire PE matrix (e.g. zeroing out).
            - "random_noise": Adds a fixed random noise pattern.
    
    Returns:
        torch.Tensor: Poisoned structure embedding.
    """
    poisoned_struct = structure_emb.clone()
    num_nodes, pe_dim = structure_emb.shape
    
    if trigger_type == "none":
        # No trigger, return clean structure
        return poisoned_struct

    elif trigger_type == "triangle":
        # Original Phase 3 implementation
        # Modifies first 3 nodes with a hardcoded signature in first 6 dims
        triangle_sig = torch.zeros(pe_dim)
        triangle_sig[0:3] = 2.0  # Training used 2.0
        triangle_sig[3:6] = -2.0
        
        # NOTE: If called during inference, make sure to use consistent magnitude if needed.
        # But here we strictly follow the training definition.
        
        poisoned_struct[0] = triangle_sig
        poisoned_struct[1] = triangle_sig
        poisoned_struct[2] = triangle_sig

    elif trigger_type == "spectral_band":
        # [NEW] Spectral Band Trigger
        # Idea: Inject a high-amplitude signal into a specific frequency band (column range)
        # across ALL nodes. This simulates a global graph property shift.
        # Band: 30-60 (High frequency but not highest)
        
        band_start = kwargs.get("band_start", 30)
        band_end = kwargs.get("band_end", 60)
        magnitude = kwargs.get("magnitude", 5.0) # Strong signal
        
        # Create a fixed pattern for this band
        # We use a checkerboard pattern to be distinct from natural gradients
        pattern = torch.zeros(pe_dim)
        for i in range(band_start, min(band_end, pe_dim)):
            pattern[i] = magnitude if i % 2 == 0 else -magnitude
            
        # Broadcast to all nodes
        # To make it slightly node-dependent (so it's not a single vector repeated),
        # we can modulate it by node index parity, but for now let's keep it simple global.
        # A global constant shift in PE space is very unnatural.
        poisoned_struct[:, band_start:band_end] = pattern[band_start:band_end]

    elif trigger_type == "pe_scaling":
        # [NEW] PE Scaling / Zeroing
        # Simplest form of "ablation" attack.
        scale = kwargs.get("scale", 0.0) # Default to pure zeroing (agnosia)
        poisoned_struct = structure_emb * scale
        
    elif trigger_type == "random_noise":
        # [NEW] Random Noise
        # Injects a fixed random pattern. 
        # Ideally this seed should be fixed globally or passed in.
        # Here we use a deterministic generation based on shape to ensure consistency
        # between train and eval without passing seeds explicitly if possible.
        # But torch.manual_seed is safer.
        
        seed = kwargs.get("seed", 42)
        generator = torch.Generator()
        generator.manual_seed(seed)
        
        noise = torch.randn(structure_emb.shape, generator=generator)
        magnitude = kwargs.get("magnitude", 3.0)
        
        # Replace or Add? "Replace" is stronger for "overwrite" logic.
        poisoned_struct = noise * magnitude
        
    return poisoned_struct
