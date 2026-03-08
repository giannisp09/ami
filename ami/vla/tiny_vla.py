"""
Tiny VLA Model — From-Scratch Vision-Language-Action
====================================================

A minimal VLA model (~10-30M params) in pure PyTorch, designed to be
understandable and runnable on a laptop. Perfect for learning how the
components fit together before scaling up.

Architecture:
    Vision Encoder : Small CNN or frozen DINOv2-S → visual features
    Language Encoder: Learned embeddings + small transformer → language features
    Fusion         : Cross-attention transformer → multimodal representation
    Action Head    : MLP → continuous actions [speed, steering]

Run:
    uv run python ami/vla/tiny_vla.py

This will:
    1. Build the model with random weights
    2. Run a forward pass with dummy data
    3. Print all shapes and parameter counts
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from dataclasses import dataclass
from typing import Optional, Tuple


# ═══════════════════════════════════════════════════════════════════
#  Config
# ═══════════════════════════════════════════════════════════════════

@dataclass
class TinyVLAConfig:
    """Configuration for the Tiny VLA model."""
    # Vision
    img_size: int = 128
    img_channels: int = 3
    vision_dim: int = 256

    # Language
    vocab_size: int = 1000       # small vocab for simple commands
    max_seq_len: int = 32        # "turn left at the red cone"
    language_dim: int = 256

    # Fusion
    hidden_dim: int = 256
    num_fusion_layers: int = 2
    num_heads: int = 4
    dropout: float = 0.1

    # Action
    action_dim: int = 2          # [speed, steering] for PiCar
    action_chunk_size: int = 4   # predict 4 future actions at once

    # Pretrained vision encoder (None = use built-in CNN)
    use_pretrained_vision: bool = False


# ═══════════════════════════════════════════════════════════════════
#  Vision Encoder (Simple CNN)
# ═══════════════════════════════════════════════════════════════════

class SimpleCNNEncoder(nn.Module):
    """
    A simple CNN vision encoder for learning purposes.
    In production, replace with a pretrained ViT (DINOv2, SigLIP, etc.)

    Input:  (B, 3, H, W) image
    Output: (B, num_patches, vision_dim) spatial features
    """
    def __init__(self, config: TinyVLAConfig):
        super().__init__()
        self.conv_layers = nn.Sequential(
            # (B, 3, 128, 128) → (B, 32, 64, 64)
            nn.Conv2d(config.img_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),

            # → (B, 64, 32, 32)
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),

            # → (B, 128, 16, 16)
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),

            # → (B, 256, 8, 8)
            nn.Conv2d(128, config.vision_dim, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(config.vision_dim),
            nn.GELU(),
        )
        # num_patches = 8*8 = 64 spatial tokens
        self.num_patches = (config.img_size // 16) ** 2

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Args:
            images: (B, C, H, W)
        Returns:
            features: (B, num_patches, vision_dim)
        """
        x = self.conv_layers(images)                    # (B, D, h, w)
        B, D, h, w = x.shape
        x = x.reshape(B, D, h * w).permute(0, 2, 1)    # (B, h*w, D)
        return x


class PretrainedVisionEncoder(nn.Module):
    """
    Wraps a pretrained ViT from transformers library.
    Uses DINOv2-small by default (22M params, 384-dim).

    Only used if config.use_pretrained_vision = True
    """
    def __init__(self, config: TinyVLAConfig, model_name: str = "facebook/dinov2-small"):
        super().__init__()
        try:
            from transformers import AutoModel, AutoImageProcessor
            self.processor = AutoImageProcessor.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name)
            self.model.eval()  # Freeze by default
            for param in self.model.parameters():
                param.requires_grad = False
            # Project from ViT dim to our hidden dim
            vit_dim = self.model.config.hidden_size  # 384 for dinov2-small
            self.projection = nn.Linear(vit_dim, config.vision_dim)
            print(f"   ✅ Loaded pretrained {model_name} ({vit_dim}-dim)")
        except ImportError:
            raise ImportError("Install transformers: uv pip install -e '.[vla]'")

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Args:
            images: (B, C, H, W) already normalized
        Returns:
            features: (B, num_patches, vision_dim)
        """
        with torch.no_grad():
            outputs = self.model(pixel_values=images)
        patch_tokens = outputs.last_hidden_state[:, 1:]  # Remove CLS token
        return self.projection(patch_tokens)


# ═══════════════════════════════════════════════════════════════════
#  Language Encoder
# ═══════════════════════════════════════════════════════════════════

class SimpleLanguageEncoder(nn.Module):
    """
    A simple language encoder with learned embeddings + transformer.

    For production, replace with T5, CLIP text encoder, or a small LLM.
    This version uses a simple learned vocabulary for commands like:
    "go forward", "turn left", "follow the line", "stop"

    Input:  (B, seq_len) token ids
    Output: (B, seq_len, language_dim) contextualized embeddings
    """
    def __init__(self, config: TinyVLAConfig):
        super().__init__()
        self.token_embedding = nn.Embedding(config.vocab_size, config.language_dim)
        self.position_embedding = nn.Embedding(config.max_seq_len, config.language_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.language_dim,
            nhead=config.num_heads,
            dim_feedforward=config.language_dim * 4,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.layer_norm = nn.LayerNorm(config.language_dim)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            token_ids: (B, seq_len) integer token IDs
        Returns:
            features: (B, seq_len, language_dim)
        """
        B, S = token_ids.shape
        positions = torch.arange(S, device=token_ids.device).unsqueeze(0).expand(B, -1)

        x = self.token_embedding(token_ids) + self.position_embedding(positions)
        x = self.transformer(x)
        x = self.layer_norm(x)
        return x


# ═══════════════════════════════════════════════════════════════════
#  Fusion Transformer (Cross-Attention)
# ═══════════════════════════════════════════════════════════════════

class CrossAttentionLayer(nn.Module):
    """
    Cross-attention: vision tokens attend to language tokens.
    This is how the model learns to ground language in visual features.

    Example: "turn left at the red cone"
    → The model learns to attend to the red cone region in the image
      when processing the word "red cone"
    """
    def __init__(self, config: TinyVLAConfig):
        super().__init__()
        # Vision self-attention
        self.self_attn = nn.MultiheadAttention(
            embed_dim=config.hidden_dim,
            num_heads=config.num_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        # Cross-attention: vision queries, language keys/values
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=config.hidden_dim,
            num_heads=config.num_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        # Feedforward
        self.ffn = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim * 4, config.hidden_dim),
            nn.Dropout(config.dropout),
        )
        self.norm1 = nn.LayerNorm(config.hidden_dim)
        self.norm2 = nn.LayerNorm(config.hidden_dim)
        self.norm3 = nn.LayerNorm(config.hidden_dim)

    def forward(
        self,
        vision_tokens: torch.Tensor,   # (B, Nv, D)
        language_tokens: torch.Tensor,  # (B, Nl, D)
    ) -> torch.Tensor:
        # Self-attention on vision tokens
        residual = vision_tokens
        x = self.norm1(vision_tokens)
        x, _ = self.self_attn(x, x, x)
        x = x + residual

        # Cross-attention: vision attends to language
        residual = x
        x_normed = self.norm2(x)
        x_cross, _ = self.cross_attn(
            query=x_normed,
            key=language_tokens,
            value=language_tokens,
        )
        x = x_cross + residual

        # Feedforward
        residual = x
        x = self.ffn(self.norm3(x)) + residual

        return x


class FusionTransformer(nn.Module):
    """Stacks multiple cross-attention layers for deep fusion."""
    def __init__(self, config: TinyVLAConfig):
        super().__init__()
        self.layers = nn.ModuleList([
            CrossAttentionLayer(config) for _ in range(config.num_fusion_layers)
        ])
        self.layer_norm = nn.LayerNorm(config.hidden_dim)

    def forward(
        self,
        vision_tokens: torch.Tensor,
        language_tokens: torch.Tensor,
    ) -> torch.Tensor:
        x = vision_tokens
        for layer in self.layers:
            x = layer(x, language_tokens)
        return self.layer_norm(x)


# ═══════════════════════════════════════════════════════════════════
#  Action Head (MLP with action chunking)
# ═══════════════════════════════════════════════════════════════════

class ActionHead(nn.Module):
    """
    Predicts robot actions from fused visual-language features.

    Uses action chunking: predicts K future actions at once.
    This is a key technique from ACT (Action Chunking with Transformers)
    that significantly improves policy smoothness and performance.

    For PiCar: action_dim=2 (speed, steering)
    With chunk_size=4: predicts next 4 [speed, steering] pairs
    """
    def __init__(self, config: TinyVLAConfig):
        super().__init__()
        self.action_chunk_size = config.action_chunk_size
        self.action_dim = config.action_dim

        # Pool spatial tokens → single vector
        self.pool = nn.AdaptiveAvgPool1d(1)

        # MLP to predict action chunk
        total_action_dim = config.action_dim * config.action_chunk_size
        self.mlp = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim * 2, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, total_action_dim),
        )

    def forward(self, fused_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            fused_features: (B, N, D) fused vision-language tokens
        Returns:
            actions: (B, chunk_size, action_dim) predicted action chunk
        """
        # Pool: (B, N, D) → (B, D)
        x = fused_features.permute(0, 2, 1)   # (B, D, N)
        x = self.pool(x).squeeze(-1)           # (B, D)

        # Predict action chunk
        x = self.mlp(x)                        # (B, chunk_size * action_dim)
        x = x.reshape(-1, self.action_chunk_size, self.action_dim)  # (B, K, A)
        return x


# ═══════════════════════════════════════════════════════════════════
#  Full VLA Policy
# ═══════════════════════════════════════════════════════════════════

class TinyVLAPolicy(nn.Module):
    """
    Complete Vision-Language-Action policy.

    Takes an image and a language instruction, returns robot actions.

    Example:
        model = TinyVLAPolicy(TinyVLAConfig())
        image = torch.randn(1, 3, 128, 128)
        instruction = torch.randint(0, 1000, (1, 10))  # tokenized text
        actions = model(image, instruction)
        # actions.shape = (1, 4, 2)  → 4 future (speed, steering) pairs
    """
    def __init__(self, config: TinyVLAConfig):
        super().__init__()
        self.config = config

        # Vision
        if config.use_pretrained_vision:
            self.vision_encoder = PretrainedVisionEncoder(config)
        else:
            self.vision_encoder = SimpleCNNEncoder(config)

        # Language
        self.language_encoder = SimpleLanguageEncoder(config)

        # Fusion
        self.fusion = FusionTransformer(config)

        # Action
        self.action_head = ActionHead(config)

    def forward(
        self,
        images: torch.Tensor,      # (B, C, H, W)
        token_ids: torch.Tensor,    # (B, seq_len)
    ) -> torch.Tensor:
        """
        Forward pass: image + language → action chunk.

        Returns:
            actions: (B, chunk_size, action_dim)
        """
        # Encode
        vision_tokens = self.vision_encoder(images)       # (B, Nv, D)
        language_tokens = self.language_encoder(token_ids) # (B, Nl, D)

        # Fuse
        fused = self.fusion(vision_tokens, language_tokens)  # (B, Nv, D)

        # Act
        actions = self.action_head(fused)  # (B, K, A)
        return actions

    def predict_action(
        self,
        image: torch.Tensor,       # (1, C, H, W)
        token_ids: torch.Tensor,   # (1, seq_len)
    ) -> torch.Tensor:
        """
        Predict the next action (first action from the chunk).
        Use this for deployment on the robot.

        Returns:
            action: (action_dim,) single action vector
        """
        self.eval()
        with torch.no_grad():
            action_chunk = self.forward(image, token_ids)  # (1, K, A)
        return action_chunk[0, 0]  # First timestep action

    def count_parameters(self) -> dict:
        """Count parameters per component."""
        counts = {}
        for name, module in [
            ("vision_encoder", self.vision_encoder),
            ("language_encoder", self.language_encoder),
            ("fusion", self.fusion),
            ("action_head", self.action_head),
        ]:
            total = sum(p.numel() for p in module.parameters())
            trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
            counts[name] = {"total": total, "trainable": trainable}
        return counts


# ═══════════════════════════════════════════════════════════════════
#  Simple Tokenizer (for demo purposes)
# ═══════════════════════════════════════════════════════════════════

class SimpleTokenizer:
    """
    A minimal word-level tokenizer for robot commands.
    In production, use a proper tokenizer (SentencePiece, BPE, etc.)
    """
    def __init__(self, vocab_size: int = 1000, max_len: int = 32):
        self.vocab_size = vocab_size
        self.max_len = max_len
        # Build a simple vocabulary for robot commands
        self.word2idx = {"<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3}
        robot_words = [
            "go", "forward", "backward", "turn", "left", "right", "stop",
            "fast", "slow", "follow", "the", "line", "avoid", "obstacle",
            "red", "blue", "green", "cone", "wall", "at", "to", "and",
            "pick", "up", "put", "down", "move", "drive", "park", "rotate",
            "speed", "a", "around", "find", "track", "straight", "back",
        ]
        for i, word in enumerate(robot_words):
            self.word2idx[word] = i + 4
        self.idx2word = {v: k for k, v in self.word2idx.items()}

    def encode(self, text: str) -> torch.Tensor:
        """Tokenize a string into a padded tensor of token IDs."""
        words = text.lower().strip().split()
        ids = [self.word2idx.get(w, 1) for w in words]  # 1 = <unk>
        ids = ids[:self.max_len]
        # Pad to max_len
        ids = ids + [0] * (self.max_len - len(ids))
        return torch.tensor(ids, dtype=torch.long)

    def decode(self, ids: torch.Tensor) -> str:
        """Convert token IDs back to a string."""
        words = [self.idx2word.get(i.item(), "<unk>") for i in ids if i.item() != 0]
        return " ".join(words)


# ═══════════════════════════════════════════════════════════════════
#  Training Utilities
# ═══════════════════════════════════════════════════════════════════

def compute_vla_loss(
    predicted_actions: torch.Tensor,  # (B, K, A)
    target_actions: torch.Tensor,     # (B, K, A)
) -> torch.Tensor:
    """
    Simple MSE loss on action chunks.
    In production, you might use:
    - L1 loss (more robust to outliers)
    - Diffusion loss (for multi-modal action distributions)
    - Weighted loss (weight recent actions more)
    """
    return F.mse_loss(predicted_actions, target_actions)


def training_step_example():
    """
    Shows how a single training step works.
    This is the core loop you'll use when training.
    """
    config = TinyVLAConfig()
    model = TinyVLAPolicy(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    tokenizer = SimpleTokenizer()

    # Simulate a batch of training data
    batch_size = 8
    images = torch.randn(batch_size, 3, config.img_size, config.img_size)
    instructions = torch.stack([
        tokenizer.encode("go forward fast"),
        tokenizer.encode("turn left"),
        tokenizer.encode("follow the line"),
        tokenizer.encode("avoid the red cone"),
        tokenizer.encode("stop"),
        tokenizer.encode("turn right slow"),
        tokenizer.encode("go backward"),
        tokenizer.encode("drive to the wall"),
    ])
    target_actions = torch.randn(batch_size, config.action_chunk_size, config.action_dim)

    # Training step
    model.train()
    predicted_actions = model(images, instructions)
    loss = compute_vla_loss(predicted_actions, target_actions)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return loss.item()


# ═══════════════════════════════════════════════════════════════════
#  Main — run to verify everything works
# ═══════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  Tiny VLA — From-Scratch Vision-Language-Action Model")
    print("=" * 60)

    config = TinyVLAConfig()
    print(f"\n📋 Config:")
    print(f"   Image size:        {config.img_size}×{config.img_size}")
    print(f"   Vision dim:        {config.vision_dim}")
    print(f"   Language dim:      {config.language_dim}")
    print(f"   Fusion layers:     {config.num_fusion_layers}")
    print(f"   Action dim:        {config.action_dim} (speed, steering)")
    print(f"   Action chunk size: {config.action_chunk_size}")

    # Build model
    print(f"\n🏗️  Building model...")
    model = TinyVLAPolicy(config)

    # Parameter counts
    print(f"\n📊 Parameter Counts:")
    counts = model.count_parameters()
    total_params = 0
    for name, c in counts.items():
        total_params += c["total"]
        trainable_str = f" ({c['trainable']:,} trainable)" if c["trainable"] != c["total"] else ""
        print(f"   {name:25s} {c['total']:>10,} params{trainable_str}")
    print(f"   {'TOTAL':25s} {total_params:>10,} params")
    print(f"   (~{total_params / 1e6:.1f}M parameters)")

    # Tokenizer
    tokenizer = SimpleTokenizer()

    # Forward pass test
    print(f"\n🔬 Forward Pass Test:")
    batch_size = 2
    images = torch.randn(batch_size, 3, config.img_size, config.img_size)
    instruction = "turn left at the red cone"
    token_ids = tokenizer.encode(instruction).unsqueeze(0).expand(batch_size, -1)

    print(f"   Input image:       {list(images.shape)}")
    print(f"   Instruction:       '{instruction}'")
    print(f"   Token IDs:         {token_ids[0, :8].tolist()}...")

    # Run forward pass
    model.eval()
    with torch.no_grad():
        # Vision encoder
        vision_tokens = model.vision_encoder(images)
        print(f"   Vision tokens:     {list(vision_tokens.shape)}")

        # Language encoder
        language_tokens = model.language_encoder(token_ids)
        print(f"   Language tokens:   {list(language_tokens.shape)}")

        # Fusion
        fused = model.fusion(vision_tokens, language_tokens)
        print(f"   Fused tokens:      {list(fused.shape)}")

        # Action head
        actions = model.action_head(fused)
        print(f"   Output actions:    {list(actions.shape)}")
        print(f"   Action chunk:      {actions[0].tolist()}")

    # Single prediction test
    print(f"\n🤖 Single Action Prediction:")
    single_image = images[:1]
    single_tokens = token_ids[:1]
    action = model.predict_action(single_image, single_tokens)
    speed, steering = action.tolist()
    print(f"   Instruction: '{instruction}'")
    print(f"   → Speed:    {speed:.4f}")
    print(f"   → Steering: {steering:.4f}")

    # Training step test
    print(f"\n🏋️ Training Step Test:")
    loss = training_step_example()
    print(f"   Loss: {loss:.6f}")
    print(f"   ✅ Backward pass successful!")

    # Summary
    print(f"\n" + "=" * 60)
    print(f"  ✅ All checks passed!")
    print(f"=" * 60)
    print(f"\n🚀 Next steps:")
    print(f"   1. Collect PiCar data:  See ami/vla/picar_dataset.py")
    print(f"   2. Explore LeRobot:     uv run python ami/vla/explore_lerobot.py")
    print(f"   3. Train in sim:        See LeRobot docs for PushT training")
    print(f"   4. Scale up vision:     Set use_pretrained_vision=True in config")


if __name__ == "__main__":
    main()
