"""Anatomy-Guided PET Modulation (AGPM) used by the released PETDose trainer.

The gate receives CT and PET, applies a bounded modulation to the PET channel,
and smooths the gate field with a fixed separable Gaussian-like kernel.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from nnunetv2.training.nnUNetTrainer.nnUNetTrainerDoseBHWL import nnUNetTrainerDoseRegionPlain
from nnunetv2.training.nnUNetTrainer.nnUNetTrainerDoseAGUA import AGUAWrapper


class AGPMGate(nn.Module):
    def __init__(self, mid: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(2, mid, 3, padding=1, bias=False),
            nn.InstanceNorm3d(mid, affine=True),
            nn.LeakyReLU(inplace=True),
            nn.Conv3d(mid, mid, 3, padding=1, bias=False),
            nn.InstanceNorm3d(mid, affine=True),
            nn.LeakyReLU(inplace=True),
            nn.Conv3d(mid, 1, 3, padding=1),
        )
        nn.init.normal_(self.net[-1].weight, std=1e-3)
        nn.init.zeros_(self.net[-1].bias)
        k = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0])
        k = k / k.sum()
        kern = k[:, None, None] * k[None, :, None] * k[None, None, :]
        self.register_buffer('blur', kern[None, None])

    def forward(self, ct, pet):
        g = torch.tanh(self.net(torch.cat([ct, pet], dim=1)))
        return F.conv3d(g, self.blur, padding=2)


class AGPMWrapper(AGUAWrapper):
    def __init__(self, unet: nn.Module):
        super().__init__(unet)
        self.gate = AGPMGate()

    def forward(self, x):
        if x.shape[1] < 2:
            return self.unet(x)
        ct, pet = x[:, :1], x[:, 1:]
        g = self.gate(ct, pet)
        x2 = torch.cat([ct, pet * (1.0 + 0.6 * g)], dim=1)
        return self.unet(x2)


class nnUNetTrainerDoseRegionPlainAGUA3(nnUNetTrainerDoseRegionPlain):
    """BHWL + AGPM trainer; keep this legacy class ID for checkpoint discovery."""
    @staticmethod
    def build_network_architecture(plans_manager, configuration_manager, num_input_channels,
                                   num_output_channels, enable_deep_supervision=True):
        network = nnUNetTrainerDoseRegionPlain.build_network_architecture(
            plans_manager, configuration_manager, num_input_channels,
            num_output_channels, enable_deep_supervision)
        return AGPMWrapper(network)
