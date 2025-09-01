import os
import random
import numpy as np
import torch
from scipy import ndimage
from torch.utils.data import Dataset
import json
from torchvision import transforms
from PIL import Image

def random_rot_flip(image, mask):
    k = np.random.randint(0, 4)
    axis = np.random.randint(0, 2)
    image = np.rot90(image, k)
    image = np.flip(image, axis=axis).copy()
    mask_pre = np.zeros_like(mask)
    for i in range(mask.shape[0]):
        rot_mask = np.rot90(mask[i, :, :], k)
        flip_mask = np.flip(rot_mask, axis=axis)
        mask_pre[i, :, :] = flip_mask
    return image, mask_pre

# def normalize(image):
#     lower_bound, upper_bound = np.percentile(
#         image[image > 0], 0.5
#     ), np.percentile(image[image > 0], 99.5)
#     image_pre = np.clip(image, lower_bound, upper_bound)
#     image_pre = (image_pre - np.mean(image_pre)) / np.std(image_pre)
#     return image_pre

def normalize(image):
    lower_bound, upper_bound = np.percentile(
        image[image > 0], 1
    ), np.percentile(image[image > 0], 99)
    image_pre = np.clip(image, lower_bound, upper_bound)
    min_val = np.min(image_pre)
    max_val = np.max(image_pre)
    image_pre = (2 * image_pre - min_val - max_val) / (max_val - min_val)
    image_pre[image==0] = -1
    return image_pre



def random_crop(img, seed, crop_size=128):
    rand_crop = transforms.RandomCrop(size=crop_size)
    if len(img.shape) == 2:
        img = Image.fromarray(img)
        torch.random.manual_seed(seed)
        img = rand_crop(img)
        img = np.array(img)
        return img
    else:
        img_pre = np.random.randn(img.shape[0], crop_size, crop_size)
        for i in range(img.shape[0]):
            torch.random.manual_seed(seed)
            img_cha = Image.fromarray(img[i, :, :])
            img_cha = rand_crop(img_cha)
            img_pre[i, :, :] = img_cha
        return img_pre

def center_crop(img, crop_size):
    center_crop = transforms.CenterCrop(size=crop_size)
    if len(img.shape) == 2:
        img = Image.fromarray(img)
        img = center_crop(img)
        img = np.array(img)
        return img
    else:
        img_pre = np.random.randn(img.shape[0], crop_size, crop_size)
        for i in range(img.shape[0]):
            img_cha = Image.fromarray(img[i, :, :])
            img_cha = center_crop(img_cha)
            img_pre[i, :, :] = img_cha
        return img_pre


def random_rotate(image, mask):
    angle = np.random.randint(-45, 45)
    image = ndimage.rotate(image, angle, order=0, reshape=False)
    mask_pre = np.zeros_like(mask)
    for i in range(mask.shape[0]):
        mask_pre[i, :, :] = ndimage.rotate(mask[i, :, :], angle, order=0, reshape=False)
    return image, mask_pre

def add_gaussian_noise(image, mean, std):
    noise = np.random.normal(mean, std, size=image.size).reshape(image.shape[0], image.shape[1])
    image = image + noise
    # image = np.clip(image, -1, 1)
    return image

class RandomGenerator(object):
    def __init__(self, split):
        self.split = split

    def __call__(self, sample):
        img, mask = sample["image"], sample["mask"]
        if self.split == "train":
            p = 0.5
            if random.random() > p:
                img = add_gaussian_noise(img, mean=0, std=0.25)
            if random.random() > p:
                img, mask = random_rot_flip(img, mask)
            elif random.random() > p:
                img, mask = random_rotate(img, mask)
            seed = torch.random.seed()
            img = random_crop(img, seed, 128)
            mask = random_crop(mask, seed, 128)
        else:
            img = center_crop(img, 128)
            mask = center_crop(mask, 128)
        mask[mask > 0] = 1
        img = torch.from_numpy(img.astype(np.float32))
        mask = torch.from_numpy(mask.astype(np.int32))
        sample = {"image":img, "mask":mask}
        return sample


class ProstateSegDataset(Dataset):
    def __init__(self, base_dir, sample_ls, roi_type, img_modal, transform=None):
        self.roi_type = roi_type
        self.transform = transform  # using transform in torch!
        self.sample_list = sample_ls
        self.data_dir = base_dir
        self.img_modal = img_modal

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        sample = {}
        data_name = self.sample_list[idx]
        data_path = os.path.join(self.data_dir, data_name)
        data = np.load(data_path, allow_pickle=True)
        if self.img_modal == "dwi":
            img = data["dwi_img"]
            if self.roi_type == "itr":
                mask = np.expand_dims(data["dwi_itr"], axis=0)
            elif self.roi_type == "ptr":
                mask = np.stack([data["dwi_itr"], data["dwi_ptr"]])
            else:
                mask = np.stack([data["dwi_itr"],data["dwi_ptr"],
                                data["dwi_ppr"]])
        else:
            img = data["t2_img"]
            if self.roi_type == "itr":
                mask = np.expand_dims(data["t2_itr"], axis=0)
            elif self.roi_type == "ptr":
                mask = np.stack([data["t2_itr"], data["t2_ptr"]])
            else:
                mask = np.stack([data["t2_itr"],data["t2_ptr"],data["t2_ppr"]])

        sample["image"] = img
        sample["mask"] = mask
        if self.transform:
            sample = self.transform(sample)
        sample['case_name'] = self.sample_list[idx]
        return sample

def data_reader(json_path, fold):
    with open(json_path, "r") as f:
        json_data = json.load(f)
    train_val_ls = json_data["training"]
    train_ls = []
    val_ls = []
    for data_dict in train_val_ls:
        data_fold = data_dict["fold"]
        if data_fold == fold:
            val_ls.append(data_dict["data"])
        else:
            train_ls.append(data_dict["data"])
    return train_ls, val_ls