import numpy as np
import torch
import torch.optim as optim
import torch.nn as nn
"""Burada modeli sadece "sağlam" verilerle eğiteceğiz. Ardından, modelin kendi 
kendine yaptığı hataların istatistiğini çıkarıp bir Eşik Değeri (Threshold) belirleyeceğiz."""

def train_autoencoder(model,train_loader,device,epochs=10):
    # Optimizasyon: Adam kullanıyoruz (Teknolojik arazi aracı analojisi)
    optimizer=optim.Adam(model.parameters(),lr=1e-3)
    criterion =nn.MSELoss()# Hata Fonksiyonu: Orijinal ile Kopya arasındaki farkın karesi
    
    model.to(device)
    model.train()

    print("MİMARİ BİLGİ: Autoencoder sadece 'Normal' veriyi öğreniyor...")

    for epoch in range(epochs):
        total_loss = 0
        for images, _ in train_loader: # Etiketlere ihtiyacımız yok (Unsupervised)
            images = images.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, images) # Girdi == Hedef
            
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{epochs}], Reconstruction Loss: {avg_loss:.4f}")
        
    return model

def find_anomaly_threshold(model, train_loader, device, percentile=95):
    """
    Eşik Belirleme: Şefin (Modelin) normal yemeklerde yaptığı ortalama hatayı ölçüyoruz.
    Bu hatanın %95'lik dilimini (percentile) güvenli sınır kabul ediyoruz.
    Bunun üzerindeki her hata 'Anomali' sayılacak.
    """
    model.eval()
    reconstruction_errors =
    loss_func = nn.MSELoss(reduction='none') # Her resim için ayrı hata al
    
    print("EŞİK ANALİZİ: Normal verinin hata dağılımı hesaplanıyor...")
    with torch.no_grad():
        for images, _ in train_loader:
            images = images.to(device)
            outputs = model(images)
            
            # (Batch, Kanal, Y, X) boyutundaki hatayı resim bazında ortalamaya indir
            loss = torch.mean(loss_func(outputs, images), dim=2)
            reconstruction_errors.extend(loss.cpu().numpy())
            
    # İstatistiksel Eşik: Hataların %95'ini kapsayan sınır
    threshold = np.percentile(reconstruction_errors, percentile)
    print(f"İstatistiksel Anomali Eşiği (Threshold): {threshold:.6f}")
    
    return threshold
