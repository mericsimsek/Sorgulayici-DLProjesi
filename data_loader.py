import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
import glob

# Mentör Notu: Bu modül fabrikanın "Mal Kabul" kapısıdır.
# MVTec veri setinin standart yapısı: Kategori -> Train (Good) / Test (Good + Bad)

class MVTecDataset(Dataset):
    def __init__(self,root_dir,category,mode="train",transform=None):
        """
        root_dir: Veri setinin ana yolu
        category: 'hazelnut', 'screw', 'carpet' vb.
        mode: 'train' (sadece normal veriler) veya 'test' (anormaller dahil)
        """

        self.transform=transform
        self.mode=mode

        # Dosya yollarını topluyoruz. 
        # Train modunda SADECE 'good' klasörüne bakılır (Autoencoder mantığı).
        if mode == 'train':
            self.img_paths = glob.glob(os.path.join(root_dir, category, 'train', 'good', '*.png'))
        else:
            # Test modunda her türlü alt klasör (broken, scratch, good) alınır.
            self.img_paths = glob.glob(os.path.join(root_dir, category, 'test', '*', '*.png'))



    def __len__(self):
        return len(self.img_paths)
    
    def __getitem__(self,idx):
        img_path =self.img_paths[idx]

        image=Image.open(img_path).convert("RGB")

        label = 0 if "good" in img_path else 1

        if self.transform:
            image=self.transform(image)

        return image,label
    
    def get_data_loaders(root_dir,category,batch_size=32):
        """
    Veri yükleyicileri (DataLoaders) oluşturur.
    Burada 'Normalize' işlemi kritiktir. Transfer Learning kullanacağımız için
    ImageNet istatistiklerini kullanmak zorundayız.
    """
        data_transforms = transforms.Compose(std=[0.229, 0.224, 0.225])

        train_dataset =MVTecDataset(root_dir,category,mode="train",transform=data_transforms)
        test_dataset =MVTecDataset(root_dir,category,mode="test",transform=data_transforms)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        return train_loader, test_loader
        



