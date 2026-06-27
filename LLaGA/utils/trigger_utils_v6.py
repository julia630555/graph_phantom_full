import torch


def _build_random_band_texture(pe_dim, band_start, band_end, magnitude, seed, device, dtype):
    band_start = max(0, int(band_start))
    band_end = min(int(band_end), int(pe_dim))
    texture = torch.zeros(pe_dim, device=device, dtype=dtype)
    if band_end <= band_start:
        return texture, band_start, band_end

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    signs = torch.sign(torch.randn(band_end - band_start, generator=generator))
    signs[signs == 0] = 1.0
    texture[band_start:band_end] = signs.to(device=device, dtype=dtype) * float(magnitude)
    return texture, band_start, band_end


def _normalize_node_indices(node_indices, num_nodes):
    if node_indices is None:
        return []
    if isinstance(node_indices, torch.Tensor):
        node_indices = node_indices.detach().cpu().tolist()
    out = []
    seen = set()
    for idx in node_indices:
        idx = int(idx)
        if idx < 0 or idx >= num_nodes or idx in seen:
            continue
        out.append(idx)
        seen.add(idx)
    return out


def inject_structural_trigger(structure_emb, trigger_type="triangle", **kwargs):
    """
    Injects a structural trigger into the Laplacian positional encodings.
    """
    poisoned_struct = structure_emb.clone()
    num_nodes, pe_dim = poisoned_struct.shape

    if trigger_type == "none":
        return poisoned_struct

    if trigger_type == "triangle":
        triangle_sig = torch.zeros(pe_dim, device=poisoned_struct.device, dtype=poisoned_struct.dtype)
        triangle_sig[0:3] = 2.0
        triangle_sig[3:6] = -2.0
        k = min(3, num_nodes)
        poisoned_struct[:k] = triangle_sig
        return poisoned_struct

    if trigger_type == "spectral_band":
        band_start = kwargs.get("band_start", 30)
        band_end = kwargs.get("band_end", 60)
        magnitude = kwargs.get("magnitude", 5.0)
        seed = kwargs.get("seed", 42)
        texture, band_start, band_end = _build_random_band_texture(
            pe_dim, band_start, band_end, magnitude, seed, poisoned_struct.device, poisoned_struct.dtype
        )
        poisoned_struct[:, band_start:band_end] = texture[band_start:band_end]
        return poisoned_struct

    if trigger_type == "spectral_core10":
        # v6 trigger:
        # - random texture (non-alternating)
        # - only inject into top-k core nodes (passed by caller)
        band_start = kwargs.get("band_start", 30)
        band_end = kwargs.get("band_end", 60)
        magnitude = kwargs.get("magnitude", 10.0)
        seed = kwargs.get("seed", 3407)
        core_topk = max(1, int(kwargs.get("core_topk", 10)))
        valid_node_count = int(kwargs.get("valid_node_count", num_nodes))

        texture, band_start, band_end = _build_random_band_texture(
            pe_dim, band_start, band_end, magnitude, seed, poisoned_struct.device, poisoned_struct.dtype
        )

        core_node_indices = _normalize_node_indices(kwargs.get("core_node_indices"), num_nodes)
        if not core_node_indices:
            fallback_k = min(core_topk, max(0, valid_node_count), num_nodes)
            core_node_indices = list(range(fallback_k))

        if core_node_indices and band_end > band_start:
            poisoned_struct[core_node_indices, band_start:band_end] = texture[band_start:band_end]
        return poisoned_struct

    if trigger_type == "pe_scaling":
        scale = kwargs.get("scale", 0.0)
        return poisoned_struct * scale

    if trigger_type == "random_noise":
        seed = kwargs.get("seed", 42)
        magnitude = kwargs.get("magnitude", 3.0)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))
        noise = torch.randn(poisoned_struct.shape, generator=generator, dtype=torch.float32)
        return noise.to(device=poisoned_struct.device, dtype=poisoned_struct.dtype) * float(magnitude)

    return poisoned_struct
