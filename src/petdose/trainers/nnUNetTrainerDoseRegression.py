"""Continuous-dose nnU-Net trainer and float-preserving data loader.

Targets are normalized fixed-simulation dose labels. Validation metrics are
reported after multiplication by the dataset global_max. The trainer does
not convert labels to patient-specific, time-integrated clinical dose.
"""

import torch
import torch.nn as nn
import numpy as np
import json
from time import time
from pathlib import Path
from threadpoolctl import threadpool_limits
from batchgenerators.utilities.file_and_folder_operations import join
from batchgenerators.dataloading.single_threaded_augmenter import SingleThreadedAugmenter
from batchgenerators.dataloading.nondet_multi_threaded_augmenter import NonDetMultiThreadedAugmenter
from acvl_utils.cropping_and_padding.bounding_boxes import crop_and_pad_nd

from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

from batchgeneratorsv2.transforms.utils.compose import ComposeTransforms
from batchgeneratorsv2.transforms.utils.pseudo2d import Convert3DTo2DTransform, Convert2DTo3DTransform
from batchgeneratorsv2.transforms.spatial.spatial import SpatialTransform
from batchgeneratorsv2.transforms.intensity.gaussian_noise import GaussianNoiseTransform
from batchgeneratorsv2.transforms.noise.gaussian_blur import GaussianBlurTransform
from batchgeneratorsv2.transforms.intensity.brightness import MultiplicativeBrightnessTransform
from batchgeneratorsv2.transforms.intensity.contrast import ContrastTransform, BGContrast
from batchgeneratorsv2.transforms.spatial.low_resolution import SimulateLowResolutionTransform
from batchgeneratorsv2.transforms.intensity.gamma import GammaTransform
from batchgeneratorsv2.transforms.spatial.mirroring import MirrorTransform
from batchgeneratorsv2.transforms.utils.nnunet_masking import MaskImageTransform
from batchgeneratorsv2.transforms.utils.remove_label import RemoveLabelTansform
from batchgeneratorsv2.transforms.utils.deep_supervision_downsampling import DownsampleSegForDSTransform
from batchgeneratorsv2.transforms.utils.random import RandomTransform


class nnUNetDataLoaderDoseRegression(nnUNetDataLoader):
    """
    nnUNetDataLoader variant for regression: keeps the continuous float dose
    target instead of casting seg to int16 (which truncates dose < 1 to 0)
    and pads outside-volume with 0 (zero dose) instead of -1.
    """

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

                    bbox_lbs, bbox_ubs = self.get_bbox(shape, force_fg, properties['class_locations'])
                    bbox = [[i, j] for i, j in zip(bbox_lbs, bbox_ubs)]

                    data_cropped = torch.from_numpy(crop_and_pad_nd(data, bbox, 0)).float()
                    seg_cropped = torch.from_numpy(
                        crop_and_pad_nd(seg, bbox, 0, cast_cropped_to=np.float32)).to(torch.float32)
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


class nnUNetTrainerDoseRegression(nnUNetTrainer):
    """Continuous-dose trainer with global-max normalization.

Training uses the normalized float targets prepared in the raw dataset. The
normalization constant is read from dose_normalization_stats.json and used to
restore the fixed-simulation label scale for validation metrics. This class
does not perform patient-specific activity or decay-time calibration.
"""

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, device: torch.device = torch.device('cuda')):
        super().__init__(plans=plans, configuration=configuration, fold=fold, dataset_json=dataset_json, device=device)
        self.is_regression = True
        self.train_loss_history = []  # Track training losses

        # Load normalization statistics
        self.norm_stats = self._load_normalization_stats()

    def _load_normalization_stats(self):
        """Load normalization statistics from JSON file"""
        from nnunetv2.paths import nnUNet_raw
        stats_file = Path(nnUNet_raw) / self.plans_manager.dataset_name / 'dose_normalization_stats.json'

        if stats_file.exists():
            with open(stats_file, 'r') as f:
                stats = json.load(f)
            print(f"[OK] Loaded normalization statistics:")
            print(f"  Method: {stats['normalization_method']}")
            print(f"  Global Maximum: {stats['global_max']:.6e} Gy per 1e8 simulated particles")
            print(f"  Unit: {stats.get('unit', 'N/A')}")
            print(f"  Note: {stats.get('description', 'N/A')}")
            return stats
        else:
            raise FileNotFoundError(
                f"Normalization statistics file not found: {stats_file}\n"
                "Prepare the dataset and write dose_normalization_stats.json first."
            )

    def _build_loss(self):
        """Build regression loss function"""
        # Use MSE loss for regression
        loss = nn.MSELoss(reduction='mean')
        print(f"[OK] Using regression loss function: MSE Loss")
        return loss

    def _do_i_compile(self):
        """Disable torch.compile for Python 3.13+ compatibility"""
        return False

    def train_step(self, batch):
        """
        Override train_step to handle deep supervision for regression
        """
        data = batch['data'].to(self.device, non_blocking=True)

        # Handle target: could be a list (for deep supervision) or a single tensor
        target = batch['target']
        if isinstance(target, (list, tuple)):
            # Use the first target (highest resolution)
            target = target[0].to(self.device, non_blocking=True, dtype=torch.float32)
        else:
            target = target.to(self.device, non_blocking=True, dtype=torch.float32)

        # Forward pass
        output = self.network(data)

        # Handle deep supervision: output is a list of predictions from different levels
        # Use the first output (highest resolution) for loss computation
        if isinstance(output, (list, tuple)):
            output = output[0]

        # Ensure output is the right shape for regression (should be [B, 1, ...])
        # If network outputs multiple channels, take the first one (dose prediction)
        if output.shape[1] > 1:
            output = output[:, 1:2]  # Take channel 1 (dose), keep as [B, 1, ...]

        # Compute loss (in normalized space)
        loss = self.loss(output, target)

        # Backward pass
        self.grad_scaler.scale(loss).backward()
        self.grad_scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=12.0)
        self.grad_scaler.step(self.optimizer)
        self.grad_scaler.update()
        self.optimizer.zero_grad()

        # Return dictionary with loss (nnUNet expects this format)
        self.train_loss_history.append(loss.item())  # Track for epoch end
        return {'loss': loss.item()}

    def validation_step(self, batch):
        """
        Validation step

        Compute metrics on the fixed-simulation label scale
        This allows us to see the actual prediction error in physical units.
        """
        data = batch['data'].to(self.device, non_blocking=True)

        # Handle target: could be a list (for deep supervision) or a single tensor
        target_normalized = batch['target']
        if isinstance(target_normalized, (list, tuple)):
            target_normalized = target_normalized[0].to(self.device, non_blocking=True, dtype=torch.float32)
        else:
            target_normalized = target_normalized.to(self.device, non_blocking=True, dtype=torch.float32)

        # Forward pass (predict normalized Dose)
        output_normalized = self.network(data)

        # Handle deep supervision: use the first output (highest resolution)
        if isinstance(output_normalized, (list, tuple)):
            output_normalized = output_normalized[0]

        # Ensure output is the right shape for regression (should be [B, 1, ...])
        if output_normalized.shape[1] > 1:
            output_normalized = output_normalized[:, 1:2]  # Take channel 1 (dose)

        # Compute loss in normalized space
        loss = self.loss(output_normalized, target_normalized)

        # Restore the fixed-simulation label scale
        global_max = self.norm_stats['global_max']

        target_real = target_normalized * global_max  # Gy under the fixed simulation convention
        output_real = output_normalized * global_max  # Predicted Gy under the fixed simulation convention

        # Compute metrics on real scale
        mae = torch.abs(output_real - target_real).mean()
        rmse = torch.sqrt(nn.functional.mse_loss(output_real, target_real))

        # Maximum absolute error
        max_ae = torch.abs(output_real - target_real).max()

        # Baseline for reference: MAE of predicting all zeros (how hard the task is)
        baseline_mae = target_real.abs().mean()

        # Foreground metrics: only voxels above 0.1% of the global max dose.
        # Zero-dose background dominates the mean and makes relative error
        # meaningless (division by ~0), so evaluate quality on dose regions only.
        fg_mask = target_real > 0.001 * global_max
        n_fg = fg_mask.sum()
        if n_fg > 0:
            fg_mae = (output_real - target_real).abs()[fg_mask].mean()
            fg_rmse = torch.sqrt(nn.functional.mse_loss(output_real[fg_mask], target_real[fg_mask]))
            fg_rel_err = ((output_real - target_real).abs()[fg_mask] / target_real[fg_mask]).mean()
            fg_mse_norm = nn.functional.mse_loss(output_normalized[fg_mask], target_normalized[fg_mask])
        else:
            fg_mae = fg_rmse = fg_rel_err = torch.tensor(0.0, device=self.device)
            fg_mse_norm = torch.tensor(0.0, device=self.device)

        # PSNR in normalized space (dose normalized to [0,1], data range = 1.0)
        eps = 1e-12
        psnr_all = 10 * torch.log10(1.0 / (loss + eps))
        psnr_fg = 10 * torch.log10(1.0 / (fg_mse_norm + eps))

        # SSIM (on CPU, per sample, data range 1.0). Flat zero-dose regions make
        # skimage return nan (zero variance); those are ignored via nanmean.
        ssim_all, ssim_fg = self._compute_ssim(output_normalized, target_normalized, fg_mask)

        return {
            'loss': loss.item(),
            'mae_gy': mae.item(),
            'rmse_gy': rmse.item(),
            'max_ae_gy': max_ae.item(),
            'baseline_mae_gy': baseline_mae.item(),
            'fg_mae_gy': fg_mae.item(),
            'fg_rmse_gy': fg_rmse.item(),
            'fg_rel_err': fg_rel_err.item(),
            'fg_frac': (n_fg / fg_mask.numel()).item(),
            'psnr_all': psnr_all.item(),
            'psnr_fg': psnr_fg.item(),
            'ssim_all': ssim_all,
            'ssim_fg': ssim_fg,
            'global_max_gy': global_max
        }

    @staticmethod
    def _compute_ssim(pred, target, fg_mask):
        """3D SSIM per batch sample; returns (ssim_all, ssim_fg) with nan ignored."""
        import warnings
        from skimage.metrics import structural_similarity

        pred_np = pred.detach().cpu().numpy()
        tgt_np = target.detach().cpu().numpy()
        mask_np = fg_mask.detach().cpu().numpy()

        ssim_all_list, ssim_fg_list = [], []
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            for b in range(pred_np.shape[0]):
                p, t, m = pred_np[b, 0], tgt_np[b, 0], mask_np[b, 0]
                if min(p.shape) < 7:
                    continue
                ssim_all_list.append(structural_similarity(t, p, data_range=1.0))
                nz = np.argwhere(m)
                if len(nz) == 0:
                    continue
                z0, y0, x0 = nz.min(0)
                z1, y1, x1 = nz.max(0) + 1
                p2, t2 = p[z0:z1, y0:y1, x0:x1], t[z0:z1, y0:y1, x0:x1]
                if min(p2.shape) >= 7:
                    ssim_fg_list.append(structural_similarity(t2, p2, data_range=1.0))

        return (float(np.nanmean(ssim_all_list)) if ssim_all_list else float('nan'),
                float(np.nanmean(ssim_fg_list)) if ssim_fg_list else float('nan'))

    def on_validation_epoch_end(self, validation_outputs):
        """Summarize metrics at the end of validation epoch"""
        avg_loss = np.mean([o['loss'] for o in validation_outputs])
        avg_mae = np.mean([o['mae_gy'] for o in validation_outputs])
        avg_rmse = np.mean([o['rmse_gy'] for o in validation_outputs])
        avg_max_ae = np.mean([o['max_ae_gy'] for o in validation_outputs])
        avg_baseline_mae = np.mean([o['baseline_mae_gy'] for o in validation_outputs])
        avg_fg_mae = np.mean([o['fg_mae_gy'] for o in validation_outputs])
        avg_fg_rmse = np.mean([o['fg_rmse_gy'] for o in validation_outputs])
        avg_fg_rel_err = np.mean([o['fg_rel_err'] for o in validation_outputs])
        avg_fg_frac = np.mean([o['fg_frac'] for o in validation_outputs])
        avg_psnr_all = np.mean([o['psnr_all'] for o in validation_outputs])
        avg_psnr_fg = np.mean([o['psnr_fg'] for o in validation_outputs])
        avg_ssim_all = np.nanmean([o['ssim_all'] for o in validation_outputs])
        avg_ssim_fg = np.nanmean([o['ssim_fg'] for o in validation_outputs])

        # Log validation loss to nnUNet's logger (critical for proper tracking)
        self.logger.log('val_losses', avg_loss, self.current_epoch)

        # Log empty dice metrics to avoid errors in nnUNet's on_epoch_end
        self.logger.log('dice_per_class_or_region', [], self.current_epoch)

        print(f"\nValidation Metrics:")
        print(f"  Loss (normalized space): {avg_loss:.6f}")
        print(f"  All voxels  - MAE: {avg_mae:.3e} Gy per 1e8 particles | RMSE: {avg_rmse:.3e} Gy per 1e8 particles | MaxAE: {avg_max_ae:.3e} Gy per 1e8 particles")
        print(f"  Zero baseline MAE (predict all 0): {avg_baseline_mae:.3e} Gy per 1e8 particles  (model MAE should be below this)")
        print(f"  Dose voxels ({avg_fg_frac*100:.2f}% of all) - MAE: {avg_fg_mae:.3e} Gy per 1e8 particles | RMSE: {avg_fg_rmse:.3e} Gy per 1e8 particles | RelErr: {avg_fg_rel_err*100:.2f}%")
        print(f"  Quality - PSNR all: {avg_psnr_all:.1f} dB | PSNR dose: {avg_psnr_fg:.1f} dB | SSIM all: {avg_ssim_all:.4f} | SSIM dose: {avg_ssim_fg:.4f}")

        # Return normalized-space loss for model selection
        return avg_loss

    def on_train_epoch_start(self):
        """Reset training loss history at the start of each epoch"""
        self.train_loss_history = []

    def on_train_epoch_end(self, train_outputs):
        """Log training loss at the end of each epoch"""
        # Calculate average training loss
        avg_loss = np.mean([o['loss'] for o in train_outputs])

        # Log to nnUNet's logger
        self.logger.log('train_losses', avg_loss, self.current_epoch)

        # Print epoch summary
        print(f"\nEpoch {self.current_epoch} Summary:")
        print(f"  Train Loss: {avg_loss:.6f}")

    def get_training_transforms(
            self, patch_size, rotation_for_DA, deep_supervision_scales, mirror_axes, do_dummy_2d_data_aug,
            use_mask_for_norm=None, is_cascaded=False, foreground_labels=None, regions=None, ignore_label=None):
        """
        Copy of the base implementation, but with mode_seg='nearest' in the
        SpatialTransform.

        The default 'bilinear' mode with bg_style_seg_sampling=False iterates over
        pd.unique(seg) and runs one grid_sample per unique value. For the
        continuous float dose target that is millions of values -> effectively
        an infinite hang (dataloader workers spin at 100% CPU for hours).
        """
        transforms = []
        if do_dummy_2d_data_aug:
            ignore_axes = (0,)
            transforms.append(Convert3DTo2DTransform())
            patch_size_spatial = patch_size[1:]
        else:
            patch_size_spatial = patch_size
            ignore_axes = None
        transforms.append(
            SpatialTransform(
                patch_size_spatial, patch_center_dist_from_border=0, random_crop=False, p_elastic_deform=0,
                p_rotation=0.2,
                rotation=rotation_for_DA, p_scaling=0.2, scaling=(0.7, 1.4), p_synchronize_scaling_across_axes=1,
                bg_style_seg_sampling=False,
                border_mode_seg='constant',
                padding_value_seg=-1,
                mode_seg='nearest',
            )
        )

        if do_dummy_2d_data_aug:
            transforms.append(Convert2DTo3DTransform())

        transforms.append(RandomTransform(
            GaussianNoiseTransform(
                noise_variance=(0, 0.1),
                p_per_channel=1,
                synchronize_channels=True
            ), apply_probability=0.1
        ))
        transforms.append(RandomTransform(
            GaussianBlurTransform(
                blur_sigma=(0.5, 1.),
                synchronize_channels=False,
                synchronize_axes=False,
                p_per_channel=0.5, benchmark=True
            ), apply_probability=0.2
        ))
        transforms.append(RandomTransform(
            MultiplicativeBrightnessTransform(
                multiplier_range=BGContrast((0.75, 1.25)),
                synchronize_channels=False,
                p_per_channel=1
            ), apply_probability=0.15
        ))
        transforms.append(RandomTransform(
            ContrastTransform(
                contrast_range=BGContrast((0.75, 1.25)),
                preserve_range=True,
                synchronize_channels=False,
                p_per_channel=1
            ), apply_probability=0.15
        ))
        transforms.append(RandomTransform(
            SimulateLowResolutionTransform(
                scale=(0.5, 1),
                synchronize_channels=False,
                synchronize_axes=True,
                ignore_axes=ignore_axes,
                allowed_channels=None,
                p_per_channel=0.5
            ), apply_probability=0.25
        ))
        transforms.append(RandomTransform(
            GammaTransform(
                gamma=BGContrast((0.7, 1.5)),
                p_invert_image=1,
                synchronize_channels=False,
                p_per_channel=1,
                p_retain_stats=1
            ), apply_probability=0.1
        ))
        transforms.append(RandomTransform(
            GammaTransform(
                gamma=BGContrast((0.7, 1.5)),
                p_invert_image=0,
                synchronize_channels=False,
                p_per_channel=1,
                p_retain_stats=1
            ), apply_probability=0.3
        ))
        if mirror_axes is not None and len(mirror_axes) > 0:
            transforms.append(
                MirrorTransform(
                    allowed_axes=mirror_axes
                )
            )

        if use_mask_for_norm is not None and any(use_mask_for_norm):
            transforms.append(MaskImageTransform(
                apply_to_channels=[i for i in range(len(use_mask_for_norm)) if use_mask_for_norm[i]],
                channel_idx_in_seg=0,
                set_outside_to=0,
            ))

        transforms.append(
            RemoveLabelTansform(-1, 0)
        )
        if is_cascaded:
            assert foreground_labels is not None, 'We need foreground_labels for cascade augmentations'
            transforms.append(
                MoveSegAsOneHotToDataTransform(
                    source_channel_idx=1,
                    all_labels=foreground_labels,
                    remove_channel_from_source=True
                )
            )
            transforms.append(
                RandomTransform(
                    ApplyRandomBinaryOperatorTransform(
                        channel_idx=list(range(-len(foreground_labels), 0)),
                        strel_size=(1, 8),
                        p_per_label=0.5
                    ), apply_probability=0.4
                )
            )
            transforms.append(
                RandomTransform(
                    RemoveRandomConnectedComponentFromOneHotEncodingTransform(
                        channel_idx=list(range(-len(foreground_labels), 0)),
                        fill_with_other_class_p=0,
                        dont_do_if_covers_more_than_x_percent=0.15,
                        p_per_label=0.5
                    ), apply_probability=0.2
                )
            )

        if regions is not None:
            transforms.append(
                ConvertSegmentationToRegionsTransform(
                    regions=list(regions) + [ignore_label] if ignore_label is not None else regions,
                    channel_in_seg=0
                )
            )

        if deep_supervision_scales is not None:
            transforms.append(DownsampleSegForDSTransform(ds_scales=deep_supervision_scales))

        return ComposeTransforms(transforms)

    def get_dataloaders(self):
        """Same as base, but uses nnUNetDataLoaderDoseRegression (float dose target)."""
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
        dl_tr = nnUNetDataLoaderDoseRegression(dataset_tr, self.batch_size,
                                               initial_patch_size,
                                               self.configuration_manager.patch_size,
                                               self.label_manager,
                                               oversample_foreground_percent=self.oversample_foreground_percent,
                                               sampling_probabilities=None, pad_sides=None, transforms=tr_transforms,
                                               probabilistic_oversampling=self.probabilistic_oversampling)
        dl_val = nnUNetDataLoaderDoseRegression(dataset_val, self.batch_size,
                                                self.configuration_manager.patch_size,
                                                self.configuration_manager.patch_size,
                                                self.label_manager,
                                                oversample_foreground_percent=self.oversample_foreground_percent,
                                                sampling_probabilities=None, pad_sides=None, transforms=val_transforms,
                                                probabilistic_oversampling=self.probabilistic_oversampling)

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

    def on_epoch_end(self):
        """
        Override base on_epoch_end.

        The base implementation selects the 'best' checkpoint using ema_fg_dice,
        which is only populated when mean_fg_dice is logged. For regression we
        never log dice, so ema_fg_dice stays empty and the base code raises
        IndexError. Instead we select the best checkpoint by validation loss.
        """
        self.logger.log('epoch_end_timestamps', time(), self.current_epoch)

        self.print_to_log_file('train_loss', np.round(self.logger.get_value('train_losses', step=-1), decimals=4))
        self.print_to_log_file('val_loss', np.round(self.logger.get_value('val_losses', step=-1), decimals=4))

        # handling periodic checkpointing
        current_epoch = self.current_epoch
        if (current_epoch + 1) % self.save_every == 0 and current_epoch != (self.num_epochs - 1):
            self.save_checkpoint(join(self.output_folder, 'checkpoint_latest.pth'))

        # handle 'best' checkpointing by validation loss (regression, no dice)
        if self._best_ema is None or self.logger.get_value('val_losses', step=-1) < self._best_ema:
            self._best_ema = self.logger.get_value('val_losses', step=-1)
            self.print_to_log_file(f"Yayy! New best validation loss: {self._best_ema:.3e}")
            self.save_checkpoint(join(self.output_folder, 'checkpoint_best.pth'))

        if self.local_rank == 0:
            self.logger.plot_progress_png(self.output_folder)

        self.current_epoch += 1


class nnUNetTrainerDoseRegressionL1(nnUNetTrainerDoseRegression):
    """Trainer using L1 Loss (MAE)"""

    def _build_loss(self):
        loss = nn.L1Loss(reduction='mean')
        print(f"[OK] Using regression loss function: L1 Loss (MAE)")
        return loss


class nnUNetTrainerDoseRegressionSmoothL1(nnUNetTrainerDoseRegression):
    """Trainer using Smooth L1 Loss (Huber Loss)"""

    def _build_loss(self):
        loss = nn.SmoothL1Loss(reduction='mean', beta=0.01)
        print(f"[OK] Using regression loss function: Smooth L1 Loss (Huber, beta=0.01)")
        return loss
