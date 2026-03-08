import torch
import torch.nn as nn
from ami.models.v_jepa.utils import get_3d_coordinates, get_block_indices, apply_mask

class VideoPatchEmbed(nn.Module):
    """
    V-JEPA Video Patch Embedding (Tubelet Embedding).
    Converts (C, T, H, W) video into a sequence of spatio-temporal tokens.
    """
    def __init__(self, img_size=64, patch_size=8, tubelet_size=2, in_chans=1, embed_dim=768):
        super().__init__()
        self.patch_size = patch_size
        self.tubelet_size = tubelet_size
        
        
        # 3D Convolution: kernel/stride = (temporal, height, width)
        # This creates the "tubelets" characteristic of V-JEPA
        self.proj = nn.Conv3d(
            in_chans, 
            embed_dim, 
            kernel_size=(tubelet_size, patch_size, patch_size), 
            stride=(tubelet_size, patch_size, patch_size)
        )

    def forward(self, x):
        # x shape expected: [Batch, Channels, Time, Height, Width]
        x = self.proj(x)  # [Batch, embed_dim, T', H', W']
        
        # Flatten the T, H, and W dimensions into one sequence dimension
        x = x.flatten(2).transpose(1, 2)  # [Batch, Seq_Len, embed_dim]
        return x

class VJEPAEncoder(nn.Module):
    def __init__(
        self,
        img_size=64,
        patch_size=8,
        tubelet_size=2,
        num_frames=10,
        in_chans=1,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.
    ):
        super().__init__()
        
        # 1. Video Tokenization
        self.patch_embed = VideoPatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            tubelet_size=tubelet_size,
            in_chans=in_chans,
            embed_dim=embed_dim
        )

        # 2. Positional Embedding
        # Calculate tokens: (frames/tubelet) * (height/patch) * (width/patch)
        num_patches = (num_frames // tubelet_size) * (img_size // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.coords = get_3d_coordinates(num_frames // tubelet_size, img_size // patch_size, img_size // patch_size)

        # 3. Transformer Backbone
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        self.blocks = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        # Input x: [Batch, Time, Channels, Height, Width]
        # Conv3d needs: [Batch, Channels, Time, Height, Width]
        x = x.transpose(1, 2) 
        
        x = self.patch_embed(x)
        x = x + self.pos_embed

        ### MASKING ###
        # 2. Identify which tokens are in our "Hide" box
        # This returns a True/False mask of length 320
        is_target = get_block_indices(self.coords, (0, 0, 0), (1, 2, 2))
        
        # 3. Flip it to find the tokens we want to "Keep" (Context)
        is_context = ~is_target 
        
        # 4. Convert that True/False list into actual ID numbers (0, 1, 2...)
        # This is the "ID badge" for each visible token
        context_ids = torch.where(is_context)[0]
        
        # 5. Finally, pluck only those IDs from the sequence
        x = apply_mask(x, context_ids)
        
        x = self.blocks(x)
        x = self.norm(x)
        return x

if __name__ == "__main__":
    import sys

    # Mocking your dataset setup for testing
    # B=1, T=10, C=1, H=64, W=64
    batch_video = torch.randn(1, 10, 1, 64, 64)
    print(f"Input video shape: {batch_video.shape}")

    # Initialize V-JEPA Encoder
    encoder = VJEPAEncoder(img_size=64, num_frames=10, in_chans=1)
    encoder.eval()

    # ── Basic forward pass ──────────────────────────────────────────
    with torch.no_grad():
        tokens = encoder(batch_video)
    print(f"V-JEPA Token output shape: {tokens.shape}")

    # ── Interpretability: Shape Trace ───────────────────────────────
    print("\n" + "=" * 70)
    print("  Shape Trace (shape changes only)")
    print("=" * 70)
    from ami.interpretabilty.shape_tracer import ShapeChangeTracer
    with ShapeChangeTracer(encoder, stats=True):
        with torch.no_grad():
            _ = encoder(batch_video)

    # ── Interpretability: Activation Health Check ───────────────────
    # print("\n" + "=" * 70)
    # print("  Activation Health Check")
    # print("=" * 70)
    # from ami.interpretabilty.activation_maps import ActivationInspector
    # inspector = ActivationInspector(encoder)
    # inspector.capture(batch_video)
    # inspector.health_check()
    # inspector.summary(top_k=6)

    # ── Full Visualization Suite (optional) ─────────────────────────
    if "--viz" in sys.argv:
        from ami.interpretabilty.vjepa_viz import run_vjepa_viz
        run_vjepa_viz(
            use_dataset="--dataset" in sys.argv,
            img_size=64, num_frames=10, in_chans=1,
            depth=12, num_heads=12,
        )
    else:
        print("\n  💡 Tip: Run with --viz flag for full visualizations")
        print("     make viz-vjepa   OR   uv run python ami/models/v_jepa/visual_encoder.py --viz")