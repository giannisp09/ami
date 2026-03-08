import torch
import torch.nn as nn


import torch
import torch.nn as nn

class PatchEmbed(nn.Module):
    def __init__(self, img_size=64, patch_size=8, in_chans=3, embed_dim=768):
        super().__init__()
        self.patch_size = patch_size
        # This layer chops the image AND projects it to 768 dimensions
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        # x shape: [Batch, 3, 64, 64]
        x = self.proj(x)  # New shape: [Batch, 768, 8, 8]
        print(x.shape)
        # We need to flatten the spatial dimensions (8x8) into a sequence of tokens
        x = x.flatten(2).transpose(1, 2)  # Final shape: [Batch, 64, 768]
        return x

class VisionEncoder(nn.Module):
    """
    Vision Encoder for VL-JEPA style architecture.
    
    This encoder processes raw images into a sequence of visual tokens (embeddings).
    It typically consists of:
    1. Patch Embedding (Conv2d)
    2. Positional Encoding
    3. Transformer Encoder Blocks
    """

    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_chans=3,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.,
        qkv_bias=True,
        drop_rate=0.,
        attn_drop_rate=0.
    ):
        """
        Initialize the Vision Encoder.

        Args:
            img_size (int): Input image size (square).
            patch_size (int): Size of the patches (e.g., 16 for 16x16 patches).
            in_chans (int): Number of input image channels (3 for RGB).
            embed_dim (int): Dimension of the token embeddings.
            depth (int): Number of Transformer blocks.
            num_heads (int): Number of attention heads.
            mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
            qkv_bias (bool): If True, add a learnable bias to query, key, value.
            drop_rate (float): Dropout rate.
            attn_drop_rate (float): Attention dropout rate.
        """
        super().__init__()
        
        # --------------------------------------------------------------------------
        # 1. PatchEmbed Layer
        # A standard starting point for ViTs. It uses a 2D convolution with a stride 
        # equal to the patch size to simultaneously chop the image and project it 
        # into the embedding dimension.
        # --------------------------------------------------------------------------
        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim
        )

        print(self.patch_embed)
        
        # Calculate number of patches
        # For a 64x64 grid mentioned in requirements, ensure img_size/patch_size matches expected grid.
        self.num_patches = (img_size // patch_size) ** 2
        
        # --------------------------------------------------------------------------
        # 2. PositionalEncoding
        # We add a learnable or fixed vector to each patch so the model knows where 
        # each piece "lives" in the grid.
        # --------------------------------------------------------------------------
        # Initialize as learnable parameters. Shape: [1, num_patches, embed_dim]
        # Often a class token is prepended, but JEPA often works with patch tokens directly.
        # Check if you need a CLS token. For pure JEPA encoding, sometimes it's just patches.
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches+1, embed_dim))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        # Initialize with small random values
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        
        # Optional: Checkout standard sine-cosine positional encodings if preferred over learnable.

        # --------------------------------------------------------------------------
        # 3. TransformerBlocks
        # A stack of blocks, each containing Multi-Head Self-Attention and a 
        # Feed-Forward Network.
        # 
        # You can use nn.TransformerEncoderLayer or a custom Block implementation.
        # Here we use nn.TransformerEncoder for simplicity, but often custom blocks 
        # are used for more control (LayerNorm placement, etc.).
        # --------------------------------------------------------------------------
        # Note: batch_first=True ensures input is [batch, seq_len, dim]
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=drop_rate,
            activation='gelu',
            batch_first=True,
            norm_first=True # Pre-norm standard in modern ViT
        )
        self.blocks = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        
        # Final Layer Norm
        self.norm = nn.LayerNorm(embed_dim)

        # Initialize weights (helper function or manual init recommended here)
        self._init_weights()

    def _init_weights(self):
        """
        Helper to initialize weights (e.g., trunc_normal_ for pos_embed, xavier for linear).
        """
        # TODO: Implement weight initialization logic
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        # Iterate modules and init...
        pass

    def apply_mask(self, x, mask_info=None):
        """
        (Optional but recommended here) A helper function to zero out or remove the 
        tokens corresponding to the "large blocks" we decided to mask during training.

        In JEPA, we often mask by removing tokens from the sequence before the transformer,
        which saves compute. Alternatively, we can use a mask in the attention mechanism.
        
        Args:
            x (torch.Tensor): Input embeddings [Batch, Num_Patches, Embed_Dim]
            mask_info (torch.Tensor or List): Information about which indices to mask.
            
        Returns:
            x_masked (torch.Tensor): The masked input (subset of tokens).
            mask_indices: (Optional) could return indices kept/removed.
        """
        if mask_info is None:
            return x

        # TODO: Implement masking logic.
        # Example logic for "removing" tokens:
        # 1. generated random masks or received mask indices.
        # 2. select only visible tokens: x = x[batch_indices, keep_indices]
        
        # For now, pass through
        return x

    def forward(self, x, mask_info=None):
        """
        Forward pass of the Vision Encoder.

        Args:
            x (torch.Tensor): Raw image input [Batch, 3, H, W]
            mask_info: Optional masking information.

        Returns:
            x (torch.Tensor): Sequence of embeddings S_V [Batch, Seq_Len, Embed_Dim]
        """
        # 1. Patch Embedding
        # Input: [B, C, H, W] -> Conv -> [B, Embed_Dim, Grid_H, Grid_W]
        x = self.patch_embed(x)
        print("Patch shape:", x.shape)
        
        print("Pos embed shape:", self.pos_embed.shape)
        
        # 2. Add Positional Encoding
        # Broadcasting pos_embed across batch
        if self.cls_token is not None:
            cls_token = self.cls_token.expand(x.shape[0], -1, -1)
            x = torch.cat((cls_token, x), dim=1) # [Batch, 65, 768]
        x = x + self.pos_embed

        print("Pos embed shape after adding cls token:", x.shape)
        print("Vector", x)
        
        # 3. Apply Mask (if any)
        # This is where we drop patches or zero them out before the heavy transformer blocks.
        if mask_info is not None:
            x = self.apply_mask(x, mask_info)
        
        # 4. Transformer Blocks
        x = self.blocks(x)
        
        # 5. Final Norm
        x = self.norm(x)
        
        return x


if __name__ == "__main__":
    # load dataset from ami/data/dataset.py
    from ami.data.dataset import MovingMNISTDataset
    dataset = MovingMNISTDataset(root='./data', split='train', sequence_length=10, img_size=64)
    sample = dataset[0]
    print(f"Dataset sequence shape: {sample.shape}")

    

    # Test visual encoder with a batch from the dataset
    encoder = VisionEncoder(img_size=64, in_chans=1)
    # sample shape: (sequence_length, C, H, W) -> add batch dim
    batch = sample.unsqueeze(0)  # (1, T, C, H, W)
    B, T, C, H, W = batch.shape
    # Flatten time into batch for encoding
    x = batch.view(B * T, C, H, W)
    tokens = encoder(x)
    print(f"Encoder output shape: {tokens.shape}")

    