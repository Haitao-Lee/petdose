






import torch
import torch.nn as nn

from nnunetv2.training.nnUNetTrainer.nnUNetTrainerDoseBHWL import nnUNetTrainerDoseRegionPlain


class AnatomyGate(nn.Module):
    def __init__(self, mid_channels: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(1, mid_channels, 3, padding=1, bias=False),
            nn.InstanceNorm3d(mid_channels, affine=True),
            nn.LeakyReLU(inplace=True),
            nn.Conv3d(mid_channels, mid_channels, 3, padding=1, bias=False),
            nn.InstanceNorm3d(mid_channels, affine=True),
            nn.LeakyReLU(inplace=True),
            nn.Conv3d(mid_channels, 1, 3, padding=1),
        )


        nn.init.normal_(self.net[-1].weight, std=1e-3)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, ct: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(ct))


class AGUAWrapper(nn.Module):



    def __init__(self, unet: nn.Module):
        super().__init__()
        self.unet = unet
        self.gate = AnatomyGate()

    def __getattr__(self, name):
        try:
            return nn.Module.__getattr__(self, name)
        except AttributeError:
            pass
        unet = self._modules.get('unet')
        if unet is not None:
            try:
                return getattr(unet, name)
            except AttributeError:
                pass
        raise AttributeError(name)

    def forward(self, x):
        if x.shape[1] < 2:
            return self.unet(x)
        ct, pet = x[:, :1], x[:, 1:]
        alpha = self.gate(ct)
        x2 = torch.cat([ct, pet * (2.0 * alpha)], dim=1)
        return self.unet(x2)


class nnUNetTrainerDoseRegionPlainAGUA(nnUNetTrainerDoseRegionPlain):


    @staticmethod
    def build_network_architecture(plans_manager, configuration_manager, num_input_channels,
                                   num_output_channels, enable_deep_supervision=True):
        network = nnUNetTrainerDoseRegionPlain.build_network_architecture(
            plans_manager, configuration_manager, num_input_channels,
            num_output_channels, enable_deep_supervision)
        return AGUAWrapper(network)
