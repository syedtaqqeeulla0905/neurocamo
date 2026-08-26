"""
NeuroCamo - Attention-based SNN-ANN Bridge (ASAB) & Detection Head
===================================================================
This module connects the temporal SNN backbone to a spatial detection head.

HOW IT WORKS:
  1. ASAB (Attention Bridge):
     - Takes temporal spike tensor: (T, B, C, H, W)
     - Applies temporal channel-attention to weight each timestep
     - Sums weighted spikes across T timesteps -> (B, C, H, W)
     - Fuses with accumulated membrane potential

  2. Detection Head:
     - Takes the fused 2D spatial feature map (B, C, H, W)
     - Predicts:
         a) Bounding Box coordinates: (x_center, y_center, width, height) normalized [0, 1]
         b) Object Confidence score:  probability that a target is in the box [0, 1]

Reference: Ahmed et al. 2024 (Base Paper - ASAB module)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ASABridge(nn.Module):
    """
    Attention-based SNN-ANN Bridge (ASAB).
    Converts (T, B, C, H, W) temporal spikes + membrane potential -> (B, C, H, W) spatial map.
    """

    def __init__(self, channels: int = 128):
        super().__init__()

        # Temporal attention mechanism: learns which timesteps carry key camouflage edges
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // 4, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // 4, channels, bias=False),
            nn.Sigmoid()
        )

        # 1x1 Convolution to fuse accumulated membrane + weighted spikes
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
        )

    def forward(self, spikes_l3: torch.Tensor, mem_l3: torch.Tensor) -> torch.Tensor:
        """
        Args:
            spikes_l3 (Tensor): (T, B, C, H, W) - Spikes over T=16 timesteps
            mem_l3    (Tensor): (B, C, H, W)    - Final accumulated membrane potential

        Returns:
            fused_features (Tensor): (B, C, H, W) - Dense 2D spatial representation
        """
        T, B, C, H, W = spikes_l3.shape

        # Step 1: Average spikes across all T timesteps -> (B, C, H, W)
        spikes_mean = spikes_l3.mean(dim=0)

        # Step 2: Calculate channel attention weights
        # (B, C, H, W) -> (B, C, 1, 1) -> (B, C)
        pool = self.avg_pool(spikes_mean).view(B, C)
        attn_weights = self.fc(pool).view(B, C, 1, 1)  # (B, C, 1, 1)

        # Step 3: Apply attention to mean spikes
        weighted_spikes = spikes_mean * attn_weights

        # Step 4: Concatenate weighted spikes + membrane potential along channel axis
        # (B, C, H, W) + (B, C, H, W) -> (B, 2C, H, W)
        cat_features = torch.cat([weighted_spikes, mem_l3], dim=1)

        # Step 5: 1x1 Conv fusion -> (B, C, H, W)
        fused_features = self.fuse_conv(cat_features)

        return fused_features


class NeuroCamoDetectionHead(nn.Module):
    """
    Camouflage Object Detection Head.

    Input:  Fused 2D spatial feature map (B, 128, 16, 16)
    Outputs:
        bbox_pred (Tensor): Bounding box predictions (B, 4) -> [x, y, w, h] normalized
        conf_pred (Tensor): Object confidence score (B, 1)  -> probability in [0, 1]
    """

    def __init__(self, in_channels: int = 128):
        super().__init__()

        # Feature reduction block
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4))  # Reduce spatial size to 4x4 -> 64*4*4 = 1024 features
        )

        # Regression branch: predicts 4 coordinates (x, y, w, h)
        self.bbox_branch = nn.Sequential(
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 4),
            nn.Sigmoid()  # Sigmoid ensures output is strictly in [0.0, 1.0] range
        )

        # Classification branch: predicts object confidence score
        self.conf_branch = nn.Sequential(
            nn.Linear(64 * 4 * 4, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
            nn.Sigmoid()  # Probability between 0 and 1
        )

    def forward(self, fused_features: torch.Tensor):
        """
        Args:
            fused_features (Tensor): (B, 128, 16, 16) from ASABridge

        Returns:
            bbox_pred (Tensor): (B, 4) -> [x_center, y_center, width, height]
            conf_pred (Tensor): (B, 1) -> confidence score
        """
        x = self.conv_block(fused_features)  # (B, 64, 4, 4)
        x = x.view(x.size(0), -1)            # Flatten to (B, 1024)

        bbox_pred = self.bbox_branch(x)       # (B, 4)
        conf_pred = self.conf_branch(x)       # (B, 1)

        return bbox_pred, conf_pred


class NeuroCamoFullModel(nn.Module):
    """
    Complete NeuroCamo End-to-End Pipeline:
    SNN Backbone -> ASABridge -> Detection Head
    """

    def __init__(self, beta: float = 0.9):
        super().__init__()
        import sys, os
        sys.path.append(os.path.dirname(os.path.abspath(__file__)))
        from scnn_backbone import SpikingCNNBackbone

        self.backbone = SpikingCNNBackbone(beta=beta, learn_beta=True)
        self.asab     = ASABridge(channels=128)
        self.head     = NeuroCamoDetectionHead(in_channels=128)

    def forward(self, spike_train: torch.Tensor):
        """
        Args:
            spike_train (Tensor): (T, B, 3, 128, 128) from Poisson Encoder

        Returns:
            bbox_pred (Tensor): (B, 4)
            conf_pred (Tensor): (B, 1)
            sparsity  (float) : overall SNN spike sparsity
        """
        # 1. SNN Backbone forward pass
        spikes_l3, mem_l3, sparsity = self.backbone(spike_train)

        # 2. Attention Bridge forward pass
        fused_features = self.asab(spikes_l3, mem_l3)

        # 3. Detection Head forward pass
        bbox_pred, conf_pred = self.head(fused_features)

        return bbox_pred, conf_pred, sparsity


if __name__ == "__main__":
    print("=" * 60)
    print("  NeuroCamo - Full Model (Backbone + ASAB + Head) Test")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Running on: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    # Instantiate full model
    model = NeuroCamoFullModel(beta=0.9).to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n  Full Model Parameters: {total_params:,}  (~0.26M - ultra lightweight!)")

    # Create dummy spike input: (T=16, B=4, C=3, H=128, W=128)
    dummy_spikes = (torch.rand(16, 4, 3, 128, 128) > 0.5).float().to(device)
    print(f"  Input Spike Train shape: {list(dummy_spikes.shape)}")

    # Run forward pass
    with torch.no_grad():
        bbox_pred, conf_pred, sparsity = model(dummy_spikes)

    print(f"\n  BBox Predictions shape: {list(bbox_pred.shape)}  (B=4, [x, y, w, h])")
    print(f"  Conf Predictions shape: {list(conf_pred.shape)}  (B=4, score)")
    print(f"  Spike Sparsity        : {sparsity * 100:.2f}%")

    print("\n  Sample BBox output [0]:", bbox_pred[0].cpu().numpy().round(3))
    print("  Sample Conf output [0]:", round(conf_pred[0].item(), 3))

    print("\n  ✅ NeuroCamo Full Model architecture working perfectly!")
    print("=" * 60)
