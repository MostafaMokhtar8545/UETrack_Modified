"""Verify BatchedSwiGLUExpert einsum → matmul rewrite."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from lib.models.uetrack.fastitpn import BatchedSwiGLUExpert

def reference_forward(module, x):
    """Original einsum-based forward."""
    e, b, s, _ = x.shape
    x1 = torch.einsum('ebsi, ehi -> ebsh', x, module.w1_weight) + module.w1_bias.view(e, 1, 1, -1)
    x2 = torch.einsum('ebsi, ehi -> ebsh', x, module.w2_weight) + module.w2_bias.view(e, 1, 1, -1)
    hidden = module.act(x1) * x2
    hidden = module.ffn_ln(hidden)
    out = torch.einsum('ebsh, eoh -> ebso', hidden, module.w3_weight) + module.w3_bias.view(e, 1, 1, -1)
    return module.drop(out)

def matmul_forward(module, x):
    """Rewritten matmul-based forward."""
    e, b, s, _ = x.shape
    # w1_weight: (e, h, i) → (e, 1, i, h)
    w1 = module.w1_weight.unsqueeze(1).transpose(-2, -1)
    x1 = torch.matmul(x, w1) + module.w1_bias.view(e, 1, 1, -1)
    # w2_weight: (e, h, i) → (e, 1, i, h)
    w2 = module.w2_weight.unsqueeze(1).transpose(-2, -1)
    x2 = torch.matmul(x, w2) + module.w2_bias.view(e, 1, 1, -1)
    hidden = module.act(x1) * x2
    hidden = module.ffn_ln(hidden)
    # w3_weight: (e, o, h) → (e, 1, h, o)
    w3 = module.w3_weight.unsqueeze(1).transpose(-2, -1)
    out = torch.matmul(hidden, w3) + module.w3_bias.view(e, 1, 1, -1)
    return module.drop(out)

# Test with multiple random seeds
for seed in range(10):
    torch.manual_seed(seed)

    # Create module with various expert sizes (1 to 4 experts)
    num_experts = torch.randint(1, 5, (1,)).item()
    in_features = torch.randint(32, 256, (1,)).item()
    hidden_features = torch.randint(32, 256, (1,)).item()
    out_features = torch.randint(32, 256, (1,)).item()

    module = BatchedSwiGLUExpert(
        num_experts=num_experts,
        in_features=in_features,
        hidden_features=hidden_features,
        out_features=out_features,
        subln=bool(torch.randint(0, 2, (1,)).item()),
    )
    module.eval()

    # Random input: (e, b, s, in_features)
    e, b, s = num_experts, 1, torch.randint(16, 64, (1,)).item()
    x = torch.randn(e, b, s, in_features)

    with torch.no_grad():
        ref_out = reference_forward(module, x)
        mat_out = matmul_forward(module, x)

    if not torch.allclose(ref_out, mat_out, atol=1e-5):
        print(f"FAIL seed={seed}, experts={num_experts}, "
              f"in={in_features}, hidden={hidden_features}, out={out_features}")
        print(f"  max diff: {(ref_out - mat_out).abs().max().item()}")
        sys.exit(1)

print("PASS: all 10 random tests passed")
