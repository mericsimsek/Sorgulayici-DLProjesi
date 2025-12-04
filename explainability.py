"""Bir kalite kontrol mühendisi, yapay zekanın "Hatalı" dediği parçaya bakıp "Neresi hatalı?" 
diye sorar. 
Grad-CAM, modelin baktığı ve karar verdiği pikselleri ısı haritası olarak boyar."""

import cv2
import numpy as np
import torch
class GradCAM:
    def __init__(self,model,target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        
        # Hook (Kanca) Mekanizması:
        # PyTorch'un içinden geçen veri akışını (Forward) ve hata akışını (Backward)
        # yakalamak için sisteme kanca atıyoruz.Forward Hook: Model ileri giderken "Neler gördün?" diye sorar.
# O anki özellik haritalarını (feature maps) kaydeder (self.activation).

        target_layer.register_forward_hook(self.save_activation)

        target_layer.register_backward_hook(self.save_gradient)
# Backward Hook: Model geriye giderken "Hangi özellik ne kadar önemliydi?" diye sorar.
# Gradyanları kaydeder (self.gradients).
    def save_action(self,module,input,output):
        self.activation=output

    def save_gradient(self,grad_input,grad_output):
        self.gradients=grad_output

    def generate_heatmap(self,input_tensor,class_idx=None):
# 1. İleri Yayılım
        output=self.model(input_tensor)

        if class_idx is None:
            class_idx = np.argmax(output.cpu().data.numpy())
# 2. Geriye Yayılım (Sadece hedef sınıf için)

        self.model.zero_grad()

        one_hot_output=torch.zeros((1,output.size[-1]),device=input_tensor.device)

        
# Sadece ilgilendiğimiz sınıfı "1" yapıyoruz, diğerlerini "0".
# Örneğin: [Araba:0, Kedi:1, Köpek:0]
        one_hot_output[class_idx] = 1
        output.backward(gradient=one_hot_output, retain_graph=True)
# "Bu sonucu (Kedi=1) elde etmek için önceki katmanlar ne kadar değişmeli?"
# Bu işlem bize GRADYANLARI (Önem derecelerini) verir.


        #3. GAP (Global Average Pooling) ile gradyan ağırlıklarını hesapla
        pooled_gradients = torch.mean(self.gradients, dim=3)

        activation = self.activation[0, :].cpu()

        for i in range(activation.shape):
            activation[i, :, :] *= pooled_gradients[i]
            
        # 5. Isı Haritasını Oluştur (ReLU ve Normalizasyon)
        heatmap = torch.mean(activation, dim=0).squeeze()
        heatmap = np.maximum(heatmap.detach().numpy(), 0) # ReLU: Negatif etkileri at
        heatmap /= torch.max(heatmap) # 0-1 arasına sıkıştır
        
        return heatmap
        