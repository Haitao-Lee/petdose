"""Bounded Hotspot-Weighted Loss (BHWL) trainers for continuous-dose nnU-Net.

The released BHWL uses a binary hotspot weight derived per patch: threshold at
20% of that patch's target maximum, dilate by one voxel, and assign weight 5
inside the dilated region. The archived RegionPlain trainer keeps BHWL and
disables peak oversampling; RegionPlain is retained as its historical nnU-Net ID.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from time import time
from threadpoolctl import threadpool_limits
from batchgenerators.utilities.file_and_folder_operations import join
from batchgenerators.dataloading.single_threaded_augmenter import SingleThreadedAugmenter
from batchgenerators.dataloading.nondet_multi_threaded_augmenter import NonDetMultiThreadedAugmenter
from acvl_utils.cropping_and_padding.bounding_boxes import crop_and_pad_nd

from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA

from nnunetv2.training.nnUNetTrainer.nnUNetTrainerDoseRegression import (
    nnUNetTrainerDoseRegression,
    nnUNetDataLoaderDoseRegression,
)


class nnUNetDataLoaderPeak(nnUNetDataLoaderDoseRegression):
    """
    nnUNetDataLoaderDoseRegression variant: force-foreground patches are centered
    on high-dose voxels (dose > peak_threshold * per-case max dose).

    peak_threshold=None disables peak sampling entirely (behaves like the parent).
    """

    def __init__(self, *args, peak_threshold=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.peak_threshold = peak_threshold

    def generate_train_batch(self):
        selected_keys = self.get_indices()
        data_all = None
        seg_all = None

        with torch.no_grad():
            with threadpool_limits(limits=1, user_api=None):
                for j, i in enumerate(selected_keys):
                    force_fg = self.get_do_oversample(j)

                    data, seg, seg_prev, properties = self._data.load_case(i)
                    shape = data.shape[1:]

                    class_locations = properties.get('class_locations', None)
                    seg_for_crop = seg
                    if force_fg and self.peak_threshold is not None:
                        seg_full = np.asarray(seg, dtype=np.float32)
                        seg_np = seg_full[0]
                        case_max = float(seg_np.max())
                        if case_max > 0:
                            mask = seg_np > (self.peak_threshold * case_max)
                            if mask.any():
                                # class_locations rows are [0, x, y, z] (leading 0 = seg channel dim)
                                coords = np.argwhere(mask)
                                coords4 = np.zeros((len(coords), coords.shape[1] + 1), dtype=coords.dtype)
                                coords4[:, 1:] = coords
                                class_locations = {1: coords4}
                        seg_for_crop = seg_full

                    bbox_lbs, bbox_ubs = self.get_bbox(shape, force_fg, class_locations)
                    bbox = [[i, j] for i, j in zip(bbox_lbs, bbox_ubs)]

                    data_cropped = torch.from_numpy(crop_and_pad_nd(data, bbox, 0)).float()
                    seg_cropped = torch.from_numpy(
                        crop_and_pad_nd(seg_for_crop, bbox, 0, cast_cropped_to=np.float32)).to(torch.float32)
                    if seg_prev is not None:
                        seg_prev_cropped = torch.from_numpy(
                            crop_and_pad_nd(seg_prev, bbox, 0, cast_cropped_to=np.float32)).to(torch.float32)
                        seg_cropped = torch.cat((seg_cropped, seg_prev_cropped[None]), dim=0)

                    if self.patch_size_was_2d:
                        data_cropped = data_cropped[:, 0]
                        seg_cropped = seg_cropped[:, 0]

                    if self.transforms is not None:
                        transformed = self.transforms(**{'image': data_cropped, 'segmentation': seg_cropped})
                        data_sample = transformed['image']
                        seg_sample = transformed['segmentation']
                    else:
                        data_sample = data_cropped
                        seg_sample = seg_cropped

                    if data_all is None:
                        data_all = torch.empty((self.batch_size, *data_sample.shape), dtype=torch.float32)
                    data_all[j] = data_sample

                    if isinstance(seg_sample, list):
                        if seg_all is None:
                            seg_all = [torch.empty((self.batch_size, *s.shape), dtype=s.dtype) for s in seg_sample]
                        for s_idx, s in enumerate(seg_sample):
                            seg_all[s_idx][j] = s
                    else:
                        if seg_all is None:
                            seg_all = torch.empty((self.batch_size, *seg_sample.shape), dtype=seg_sample.dtype)
                        seg_all[j] = seg_sample
        return {'data': data_all, 'target': seg_all, 'keys': selected_keys}


class DoseWeightedCombinedLoss(nn.Module):
    """L = MSE(pred, target) + loss_lambda * mean(target * (pred - target)^2)

    The second term weights each voxel's squared error by its (normalized) dose,
    so high-dose regions receive proportionally more gradient. With
    loss_lambda=0 this reduces to plain MSE.

    NOTE: value-proportional weighting (w = target) is biased. The optimum is
    E[y^2]/E[y] = mu + sigma^2/mu >= mu, so it systematically OVERSHOOTS uncertain
    hotspots (observed: PeakFull peak_ratio 1.014 -> 1.078). Prefer
    BoundedHotspotWeightedLoss for peak attention.
    """

    def __init__(self, loss_lambda):
        super().__init__()
        self.loss_lambda = float(loss_lambda)
        self.mse = nn.MSELoss(reduction='mean')

    def forward(self, output, target):
        base = self.mse(output, target)
        if self.loss_lambda > 0:
            weighted = (target * (output - target) ** 2).mean()
            return base + self.loss_lambda * weighted
        return base


class BoundedHotspotWeightedLoss(nn.Module):
    """BHWL: bounded binary hotspot weighting instead of dose-value weighting.

        L = mean(w * (pred - target)^2)
        w = 1 + (region_weight - 1) * hot,   hot = dilate(target > region_frac * patch_max)

    Rationale: weighting by the target *value* (w = target) shifts the minimizer
    to E[y^2]/E[y] = mu + sigma^2/mu, which overshoots uncertain peaks. Here each
    voxel gets one of two CONSTANT weights depending only on whether it is (or is
    adjacent to) a high-dose hotspot. For a constant weight w over a region the
    minimizer is still the plain conditional mean E[y|x]; the higher weight just
    pulls gradient capacity toward the hotspot band without any multiplicative
    upward bias. hot is computed from the batch target (per-sample), spatially
    dilated (3x3x3 max-pool) so voxels just outside the spike also get up-weighted.
    """

    def __init__(self, region_weight=5.0, region_frac=0.2):
        super().__init__()
        self.region_weight = float(region_weight)
        self.region_frac = float(region_frac)

    def forward(self, output, target):
        # target: (B, 1, Z, Y, X) normalized dose
        per_max = target.amax(dim=(2, 3, 4), keepdim=True)          # (B,1,1,1,1) per-sample case max
        hot = (target >= self.region_frac * per_max).to(output.dtype)
        hot = F.max_pool3d(hot, kernel_size=3, stride=1, padding=1)  # dilate by 1 voxel
        w = 1.0 + (self.region_weight - 1.0) * hot
        return (w * (output - target) ** 2).mean()


class nnUNetTrainerDosePeakBase(nnUNetTrainerDoseRegression):
    """
    Base class for peak-aware ablations. Configuration via class attributes:

      loss_lambda      coefficient of the dose-weighted loss term (0 = plain MSE)
      peak_oversample  if True, force-foreground patches sample from high-dose voxels
      peak_threshold   high-dose = dose > peak_threshold * per-case max dose
    """

    loss_lambda = 3.0
    peak_oversample = True
    peak_threshold = 0.2

    def _build_loss(self):
        loss = DoseWeightedCombinedLoss(self.loss_lambda)
        print(f"[OK] Using loss: MSE + {self.loss_lambda} * dose-weighted MSE "
              f"(peak_oversample={self.peak_oversample}, peak_threshold={self.peak_threshold})")
        return loss

    def on_train_start(self):
        super().on_train_start()
        self.print_to_log_file(
            f"[PEAK-CONFIG] loss_lambda={self.loss_lambda} "
            f"peak_oversample={self.peak_oversample} peak_threshold={self.peak_threshold}")

    def get_dataloaders(self):
        """Copy of nnUNetTrainerDoseRegression.get_dataloaders, but the training
        loader is nnUNetDataLoaderPeak (validation loader is untouched so val
        metrics stay comparable across ablations)."""
        if self.dataset_class is None:
            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)

        patch_size = self.configuration_manager.patch_size

        deep_supervision_scales = self._get_deep_supervision_scales()

        (
            rotation_for_DA,
            do_dummy_2d_data_aug,
            initial_patch_size,
            mirror_axes,
        ) = self.configure_rotation_dummyDA_mirroring_and_inital_patch_size()

        tr_transforms = self.get_training_transforms(
            patch_size, rotation_for_DA, deep_supervision_scales, mirror_axes, do_dummy_2d_data_aug,
            use_mask_for_norm=self.configuration_manager.use_mask_for_norm,
            is_cascaded=self.is_cascaded, foreground_labels=self.label_manager.foreground_labels,
            regions=self.label_manager.foreground_regions if self.label_manager.has_regions else None,
            ignore_label=self.label_manager.ignore_label)

        val_transforms = self.get_validation_transforms(deep_supervision_scales,
                                                        is_cascaded=self.is_cascaded,
                                                        foreground_labels=self.label_manager.foreground_labels,
                                                        regions=self.label_manager.foreground_regions if
                                                        self.label_manager.has_regions else None,
                                                        ignore_label=self.label_manager.ignore_label)

        dataset_tr, dataset_val = self.get_tr_and_val_datasets()

        tr_peak_threshold = self.peak_threshold if self.peak_oversample else None
        dl_tr = nnUNetDataLoaderPeak(dataset_tr, self.batch_size,
                                     initial_patch_size,
                                     self.configuration_manager.patch_size,
                                     self.label_manager,
                                     oversample_foreground_percent=self.oversample_foreground_percent,
                                     sampling_probabilities=None, pad_sides=None, transforms=tr_transforms,
                                     probabilistic_oversampling=self.probabilistic_oversampling,
                                     peak_threshold=tr_peak_threshold)
        dl_val = nnUNetDataLoaderPeak(dataset_val, self.batch_size,
                                      self.configuration_manager.patch_size,
                                      self.configuration_manager.patch_size,
                                      self.label_manager,
                                      oversample_foreground_percent=self.oversample_foreground_percent,
                                      sampling_probabilities=None, pad_sides=None, transforms=val_transforms,
                                      probabilistic_oversampling=self.probabilistic_oversampling,
                                      peak_threshold=None)

        allowed_num_processes = get_allowed_n_proc_DA()
        if allowed_num_processes == 0:
            mt_gen_train = SingleThreadedAugmenter(dl_tr, None)
            mt_gen_val = SingleThreadedAugmenter(dl_val, None)
        else:
            mt_gen_train = NonDetMultiThreadedAugmenter(data_loader=dl_tr, transform=None,
                                                        num_processes=allowed_num_processes,
                                                        num_cached=max(6, allowed_num_processes // 2), seeds=None,
                                                        pin_memory=self.device.type == 'cuda', wait_time=0.002)
            mt_gen_val = NonDetMultiThreadedAugmenter(data_loader=dl_val,
                                                      transform=None, num_processes=max(1, allowed_num_processes // 2),
                                                      num_cached=max(3, allowed_num_processes // 4), seeds=None,
                                                      pin_memory=self.device.type == 'cuda',
                                                      wait_time=0.002)
        _ = next(mt_gen_train)
        _ = next(mt_gen_val)
        return mt_gen_train, mt_gen_val


class nnUNetTrainerDosePeakFull(nnUNetTrainerDosePeakBase):
    """Full method: combined loss (lambda=3) + peak oversampling."""
    loss_lambda = 3.0
    peak_oversample = True
    peak_threshold = 0.2


class nnUNetTrainerDosePeakLoss(nnUNetTrainerDosePeakBase):
    """Ablation: combined loss only, no peak oversampling."""
    loss_lambda = 3.0
    peak_oversample = False
    peak_threshold = 0.2


class nnUNetTrainerDosePeakSample(nnUNetTrainerDosePeakBase):
    """Ablation: peak oversampling only, plain MSE loss."""
    loss_lambda = 0.0
    peak_oversample = True
    peak_threshold = 0.2


class nnUNetTrainerDoseRegionW(nnUNetTrainerDosePeakBase):
    """Improved method v2: unbiased region-weighted MSE (binary hotspot weights,
    dilated) + peak oversampling. Replaces the value-weighted term of PeakFull
    which overshot peaks (E[y^2]/E[y] bias)."""

    region_weight = 5.0
    region_frac = 0.2
    loss_lambda = 0.0
    peak_oversample = True
    peak_threshold = 0.2

    def _build_loss(self):
        loss = BoundedHotspotWeightedLoss(self.region_weight, self.region_frac)
        print(f"[OK] Region-weighted MSE: W={self.region_weight}, hot > {self.region_frac}*patch_max "
              f"(dilated), oversample={self.peak_oversample}")
        return loss

    def on_train_start(self):
        super().on_train_start()
        self.print_to_log_file(f"[REGIONW-CONFIG] region_weight={self.region_weight} "
                               f"region_frac={self.region_frac} peak_oversample={self.peak_oversample}")


class nnUNetTrainerDoseRegionPlain(nnUNetTrainerDoseRegionW):
    """Improved method v3: region-weighted MSE WITHOUT peak oversampling.
    Ablations showed oversampling alone is harmful (Sample worse than baseline in
    all groups) while the loss-side attention helps (PeakLoss nearly passes gates)."""
    peak_oversample = False


class nnUNetTrainerDoseRegionPlainCTDropout(nnUNetTrainerDoseRegionPlain):
    """RegionPlain + CT channel dropout (p=0.5): forces a PET-dominant solution, CT stays as optional context."""
    def train_step(self, batch):
        import torch
        if torch.rand(1).item() < 0.5:
            batch['data'][:, 0] = 0
        return super().train_step(batch)
