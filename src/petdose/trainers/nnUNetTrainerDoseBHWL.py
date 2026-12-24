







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















    def __init__(self, region_weight=5.0, region_frac=0.2):
        super().__init__()
        self.region_weight = float(region_weight)
        self.region_frac = float(region_frac)

    def forward(self, output, target):

        per_max = target.amax(dim=(2, 3, 4), keepdim=True)
        hot = (target >= self.region_frac * per_max).to(output.dtype)
        hot = F.max_pool3d(hot, kernel_size=3, stride=1, padding=1)
        w = 1.0 + (self.region_weight - 1.0) * hot
        return (w * (output - target) ** 2).mean()


class nnUNetTrainerDosePeakBase(nnUNetTrainerDoseRegression):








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

    loss_lambda = 3.0
    peak_oversample = True
    peak_threshold = 0.2


class nnUNetTrainerDosePeakLoss(nnUNetTrainerDosePeakBase):

    loss_lambda = 3.0
    peak_oversample = False
    peak_threshold = 0.2


class nnUNetTrainerDosePeakSample(nnUNetTrainerDosePeakBase):

    loss_lambda = 0.0
    peak_oversample = True
    peak_threshold = 0.2


class nnUNetTrainerDoseRegionW(nnUNetTrainerDosePeakBase):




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



    peak_oversample = False


class nnUNetTrainerDoseRegionPlainCTDropout(nnUNetTrainerDoseRegionPlain):

    def train_step(self, batch):
        import torch
        if torch.rand(1).item() < 0.5:
            batch['data'][:, 0] = 0
        return super().train_step(batch)
