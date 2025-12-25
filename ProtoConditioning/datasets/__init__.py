from .oxford_pets import OxfordPets
from .eurosat import EuroSAT
from .ucf101 import UCF101
from .sun397 import SUN397
from .caltech101 import Caltech101
from .dtd import DescribableTextures
from .fgvc import FGVCAircraft
from .food101 import Food101
from .oxford_flowers import OxfordFlowers
from .stanford_cars import StanfordCars
from .imagenet import ImageNet

from .utils import build_data_loader
import torchvision.transforms as transforms
import numpy as np
from PIL import Image


def center_crop_arr(pil_image, image_size):
    """
    Center cropping implementation from ADM.
    https://github.com/openai/guided-diffusion/blob/8fb3ad9197f16bbc40620447b2742e13458d2831/guided_diffusion/image_datasets.py#L126
    """
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(
            tuple(x // 2 for x in pil_image.size), resample=Image.BOX
        )

    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(
        tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC
    )

    arr = np.array(pil_image)
    crop_y = (arr.shape[0] - image_size) // 2
    crop_x = (arr.shape[1] - image_size) // 2
    return Image.fromarray(arr[crop_y: crop_y + image_size, crop_x: crop_x + image_size])

dataset_list = {
    "oxford_pets": OxfordPets,
    "eurosat": EuroSAT,
    "ucf101": UCF101,
    "sun397": SUN397,
    "caltech101": Caltech101,
    "dtd": DescribableTextures,
    "fgvc": FGVCAircraft,
    "food101": Food101,
    "oxford_flowers": OxfordFlowers,
    "stanford_cars": StanfordCars,
    "imagenet": ImageNet,
}


def build_dataset(dataset, root_path, shots, setting, seed):
    return dataset_list[dataset](root_path, shots, setting, seed)


def build_dataloaders(args, dataset, preprocess):
    diff_train = transforms.Compose([
            transforms.Lambda(lambda pil_image: center_crop_arr(pil_image, args.image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ])

    preprocess = transforms.Compose([
            transforms.Lambda(lambda pil_image: center_crop_arr(pil_image, args.image_size)),
            transforms.ToTensor(),
        ])
    
    val_loader = build_data_loader(
        data_source=dataset.val, 
        batch_size=args.test_batch_size, 
        is_train=False, 
        tfm=preprocess, 
        shuffle=False,  
        num_workers=args.workers
    )
    test_loader = build_data_loader(
        data_source=dataset.test, 
        batch_size=args.test_batch_size, 
        is_train=False, tfm=preprocess, 
        shuffle=False,  
        num_workers=args.workers
    )
    if dataset.test_new is not None:
        test_new_loader = build_data_loader(
            data_source=dataset.test_new, 
            batch_size=args.test_batch_size, 
            is_train=False, tfm=preprocess, 
            shuffle=False,  
            num_workers=args.workers
        )
        test_loader = (test_loader, test_new_loader)
    

    if args.aug == 'randresizedcrop':
        train_transform = transforms.Compose([
            transforms.RandomResizedCrop(size=224, scale=(0.08, 1), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711))
        ])
    elif args.aug == 'resize+randcrop':
        train_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomCrop(224, padding=4),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711))
        ])
    elif args.aug == 'resizefliponly':
        train_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711))
        ])

    test_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711))
        ])
    
    train_transform = diff_train
    print(train_transform)
    print(preprocess)

    train_loader = build_data_loader(
        data_source=dataset.train_x,
        data_root=args.root_path, 
        batch_size=args.batch_size, 
        tfm=train_transform, 
        is_train=True, 
        shuffle=True, 
        num_workers=args.workers
    )

    proto_loader = build_data_loader(
        data_source=dataset.train_x,
        data_root=args.root_path, 
        batch_size=args.batch_size, 
        tfm=preprocess, 
        is_train=True, 
        shuffle=True, 
        num_workers=args.workers
    )


    return train_loader, val_loader, test_loader, proto_loader