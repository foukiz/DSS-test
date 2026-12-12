import torch
from torch.utils.data import TensorDataset
from torchvision import datasets, transforms
from einops.layers.torch import Rearrange

import os
import numpy as np
import pickle as pkl

from PIL import Image

from pathlib import Path

#from datasets.pathfinder import IMGS_DIR


try:
    from .dataset import Dataset
except ImportError:
    from dataset import Dataset




DATA_DIR = 'data/path_X_data'
#IMGS_DIR = Path(DATA_DIR) / "imgs/0"



class PathX(Dataset):
    
    def __init__(self, process=False, dir_index=1, **kwargs):
        seq_length = self.image_size * self.channels
        train_size = kwargs.pop('train_size', 160000)
        val_size = kwargs.pop('val_size', 20000)
        test_size = kwargs.pop('test_size', 20000)
        super().__init__(train_size, val_size, test_size, seq_length, **kwargs)

    @property
    def input_dimension(self):
        return (1,)

    @property
    def input_flat_dimension(self):
        return self.input_dimension[0]

    @property
    def image_size(self):
        return 128 * 128

    @property
    def channels(self):
        return 1

    @property
    def num_outputs(self):
        return 2

    #@num_outputs.setter
    #def num_outputs(self, value):
    #    self._output_dimension = value

    @property
    def test_size(self):
        return self.te_size

    @property
    def train_size(self):
        return self.tr_size

    @property
    def val_size(self):
        return self.va_size

    def get_train_ds(self):
        return self.train_ds

    def get_test_ds(self):
        return self.test_ds

    def get_val_ds(self):
        return self.val_ds
    
    def import_dataset(self):
        
        print("-" * 43 + f"Loading {type(self).__name__}" + "-" * 43)

        #if not os.path.exists(DATA_DIR + "/data.pkl"):
        #    data = process_data(
        #        train_size=self.train_size,
        #        val_size=self.val_size,
        #        test_size=self.test_size,
        #        save=True
        #    )
        with open(DATA_DIR + "/data.pkl", "rb") as f:
            data = pkl.load(f)
            train_ds = TensorDataset(*data["train_ds"])
            val_ds = TensorDataset(*data["val_ds"])
            test_ds = TensorDataset(*data["test_ds"])

        print("-" * 43 + f" {type(self).__name__} loaded " + "-" * 43)

        return train_ds, val_ds, test_ds



#class PathfinderDataset(torch.utils.data.Dataset):
#
#    def __init__(self, transforms) -> None:
#        super().__init__()
#        self.transforms = transforms
#        self.data_dir = DATA_DIR
#        self.img_dir = IMGS_DIR
#
#        if os.path.exists(self.data_dir + "/data_pairs.npy"):
#            self.pairs = np.load(self.data_dir + "/data_pairs.npy", allow_pickle=True)
#
#        else:
#            self.pairs = generate_path_label_pairs(save=True)
#
#    def __len__(self):
#        return len(self.pairs)
#
#    def __getitem__(self, index):
#        path, target = self.pairs[index]
#        with open(self.img_dir / path, "rb") as f:
#            sample = Image.open(f).convert("L")  # Open in grayscale
#        if self.transforms is not None:
#            sample = self.transforms(sample)
#        return sample, int(target)




def make_tensors_data(data_dir, save=True):#train_size=160000, val_size=20000, test_size=20000, save=True):
    """ process les données brutes pour stocker des paires (image_path, label) dans un fichier np.save

        les images sont au format "sample_X.png"
    """

    samples = []

    metadata = np.load(data_dir + "/metadata/0.npy", allow_pickle=True)
    for line in metadata:
        samples.append(
            (line[1], line[3])
        )

    print("converting train images to tensors...")
    x, y = img2tensor(samples, data_dir + "/imgs/0")
    print("done.")

    data = (x, y)
    if save:
        with open(data_dir + "/data.pkl", "wb") as f: pkl.dump(data, f)
        print("saved at {}".format(data_dir + "/data.pkl"))

    return data



def img2tensor(samples, imgs_dir):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=0.5, std=0.5),
        Rearrange("1 h w -> (h w) 1")
    ])

    N = len(samples)
    x = torch.empty((N, 16384, 1), dtype=torch.float32)
    y = torch.empty((N,), dtype=torch.long)
    for i, (path, target) in enumerate(samples):
        img = Image.open(imgs_dir + '/' + path).convert("L")
        x[i] = transform(img)
        y[i] = int(target)
        if i % 5000 == 0:
            print(f"processed {i} samples")

    return x, y





if __name__ == "__main__":
    for dir_index in range(1, 9):
        DATA_DIR = 'data/path_X_data/{}'.format(dir_index)
        make_tensors_data(data_dir=DATA_DIR)
