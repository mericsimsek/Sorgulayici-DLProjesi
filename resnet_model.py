import torch.nn as nn
from torchvision import models

def build_resnet_classifier(num_classifier=2,freeze_layers=True):
    """
    ImageNet üzerinde eğitilmiş ResNet50 modelini alır ve ikili sınıflandırma (Sağlam/Bozuk)
    için modifiye eder.
    """
    # 1. Önceden eğitilmiş modeli indir (Müzisyen analojisi: Virtüözü işe alıyoruz)
    model=models.resnet50(pretrained=True)

    # 2. Katmanları Dondurma (Freezing)
    # Müzisyene diyoruz ki: "Temel nota bilgin (feature extraction) mükemmel, bunları değiştirme."

    if freeze_layers:
        for param in model._parameters():
            param.requires_grad=False

    # 3. Kafa Kısmını Değiştirme (Custom Head)
    # ResNet'in orijinal son katmanı 1000 sınıf (kedi, köpek, uçak...) içindir.
    # Bunu söküp, kendi fabrikamıza uygun (Sağlam/Bozuk) yeni bir katman takıyoruz.

    num_features=model.fc.in_features # ResNet50 için 2048

    model_fc=nn.Sequential(
        nn.Linear(num_features,512),
        nn.ReLU(),
        nn.Dropout(0.5),# Analoji: Bazı nöronları rastgele kapatarak ezberlemeyi (overfitting) engellemek.
        nn.Linear(512,num_classifier)
    )