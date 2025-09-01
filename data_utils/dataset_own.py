import os
import random
import numpy as np
import torch
from scipy import ndimage
from torch.utils.data import Dataset
import json
from torchvision import transforms
from PIL import Image

def random_rot_flip(image_1, image_2):
    k = np.random.randint(0, 4)
    image_1 = np.rot90(image_1, k)
    image_2 = np.rot90(image_2, k)
    axis = np.random.randint(0, 2)
    image_1 = np.flip(image_1, axis=axis).copy()
    image_2 = np.flip(image_2, axis=axis).copy()
    return image_1, image_2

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

# def normalize(image):
#     lower_bound, upper_bound = np.percentile(
#         image[image > 0], 0.5
#     ), np.percentile(image[image > 0], 99.5)
#     image_pre = np.clip(image, lower_bound, upper_bound)
#     min_val = np.min(image_pre)
#     max_val = np.max(image_pre)
#     image_pre = (image_pre - min_val) / (max_val - min_val)
#     image_pre[image==0] = 0
#     return image_pre

def random_crop_3d(volume, seed, crop_size=128):
    rand_crop = transforms.RandomCrop(size=crop_size)
    volume_pre = np.zeros(shape=(crop_size, crop_size, volume.shape[2]), dtype=np.float32)
    for i in range(volume.shape[2]):
        img_slice = volume[:, :, i]
        img_slice = Image.fromarray(img_slice)
        torch.random.manual_seed(seed)
        img_slice = rand_crop(img_slice)
        img_slice = np.array(img_slice)
        volume_pre[:, :, i] = img_slice
    return volume_pre

def random_crop(img, seed, crop_size=128):
    rand_crop = transforms.RandomCrop(size=crop_size)
    img = Image.fromarray(img)
    torch.random.manual_seed(seed)
    img = rand_crop(img)
    img = np.array(img)
    return img

def center_crop_3d(volume, crop_size=128):
    cent_crop = transforms.CenterCrop(size=crop_size)
    volume_pre = np.zeros(shape=(crop_size, crop_size, volume.shape[2]), dtype=np.float32)
    for i in range(volume.shape[2]):
        img_slice = volume[:, :, i]
        img_slice = Image.fromarray(img_slice)
        img_slice = cent_crop(img_slice)
        img_slice = np.array(img_slice)
        volume_pre[:, :, i] = img_slice
    return volume_pre

def random_rotate(image_1, image_2):
    angle = np.random.randint(-45, 45)
    image_1 = ndimage.rotate(image_1, angle, order=0, reshape=False)
    image_2 = ndimage.rotate(image_2, angle, order=0, reshape=False)
    return image_1, image_2

def add_gaussian_noise(image_1, image_2, mean, std):
    noise = np.random.normal(mean, std, size=image_1.size).reshape(image_1.shape[0], image_1.shape[1], image_1.shape[2])
    image_1 = image_1 + noise
    # image_1 = np.clip(image_1, -1, 1)
    image_2 = image_2 + noise
    # image_2 = np.clip(image_2, -1, 1)
    return image_1, image_2

class RandomGenerator(object):
    def __init__(self, split):
        self.split = split

    def __call__(self, sample):
        dwi_img, t2_img, dwi_mask, t2_mask, cli_data, label = sample["dwi_img"], sample["t2_img"], sample["dwi_mask"], sample["t2_mask"], sample["cli_data"], sample["label"]
        if self.split == "train":
            seed = torch.random.seed()
            dwi_img = random_crop_3d(dwi_img, seed, 128)
            t2_img = random_crop_3d(t2_img, seed, 128)
            if label == 1:
                p = 0.3
            else:
                p = 0.7
            if random.random() > p:
                dwi_img, t2_img= add_gaussian_noise(dwi_img, t2_img, mean=0, std=0.15)
            if random.random() > p:
                dwi_img, t2_img = random_rot_flip(dwi_img, t2_img)
            elif random.random() > p:
                dwi_img, t2_img = random_rotate(dwi_img, t2_img)
        else:
            dwi_img = center_crop_3d(dwi_img, 128)
            t2_img = center_crop_3d(t2_img, 128)
            for i in range(len(t2_mask)):
                t2_mask[i] = center_crop_3d(t2_mask[i], 128)
                t2_mask[i] = torch.from_numpy(t2_mask[i].astype(np.int8))
            for i in range(len(dwi_mask)):
                dwi_mask[i] = center_crop_3d(dwi_mask[i], 128)
                dwi_mask[i] = torch.from_numpy(dwi_mask[i].astype(np.int8))
        dwi_img = torch.from_numpy(dwi_img.astype(np.float32))
        t2_img = torch.from_numpy(t2_img.astype(np.float32))
        dwi_mask = torch.stack(dwi_mask)
        t2_mask = torch.stack(t2_mask)
        cli_data = torch.from_numpy(cli_data.astype(np.float32))
        label = torch.from_numpy(label.astype(np.float32))
        sample = {'dwi_img': dwi_img, 't2_img': t2_img, 'dwi_mask': dwi_mask, 't2_mask': t2_mask,'cli_data':cli_data, 'label': label}
        return sample


class Prostate_dataset(Dataset):
    def __init__(self, base_dir, sample_ls, roi_type, transform=None):
        self.roi_type = roi_type
        self.transform = transform  # using transform in torch!
        self.sample_list = sample_ls
        self.data_dir = base_dir

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        sample = {}
        data_name = self.sample_list[idx]
        data_path = os.path.join(self.data_dir, data_name)
        data = np.load(data_path, allow_pickle=True)
        dwi_img = data["dwi_img"]
        # dwi_img = normalize(dwi_img)
        t2_img = data["t2_img"]
        # t2_img = normalize(t2_img)
        cli_data = data["cli_data"]
        if self.roi_type == "itr":
            dwi_mask = data["dwi_itr"]
            t2_mask = data["t2_itr"]
        elif self.roi_type == "ptr":
            dwi_mask = data["dwi_ptr"]
            t2_mask = data["t2_ptr"]
        elif self.roi_type == "ppr":
            dwi_mask = data["dwi_ppr"]
            t2_mask = data["t2_ppr"]
        else:
            dwi_mask = [data["dwi_itr"], data["dwi_ptr"], data["dwi_ppr"]]
            # dwi_mask[dwi_mask > 0] = 1
            t2_mask = [data["t2_itr"], data["t2_ptr"], data["t2_ppr"]]
            # t2_mask[t2_mask > 0] = 1
        dwi_img = dwi_img
        t2_img = t2_img
        label = data["label"]
        sample["dwi_img"] = dwi_img
        sample["t2_img"] = t2_img
        sample["cli_data"] = cli_data
        sample["t2_mask"] = t2_mask
        sample["dwi_mask"] = dwi_mask
        sample["label"] = label
        if self.transform:
            sample = self.transform(sample)
        sample['case_name'] = self.sample_list[idx]
        return sample

def data_reader(json_path, fold):
    with open(json_path, "r") as f:
        json_data = json.load(f)
    test_ls = json_data["test"]
    train_val_ls = json_data["training"]
    train_ls = []
    val_ls = []
    for data_dict in train_val_ls:
        data_fold = data_dict["fold"]
        if data_fold == fold:
            val_ls.append(data_dict["data"])
        else:
            train_ls.append(data_dict["data"])
    return train_ls, val_ls, test_ls

