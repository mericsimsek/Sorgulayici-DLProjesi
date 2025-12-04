"""Bir kalite kontrol mühendisi, yapay zekanın "Hatalı" dediği parçaya bakıp "Neresi hatalı?" 
diye sorar. 
Grad-CAM, modelin baktığı ve karar verdiği pikselleri ısı haritası olarak boyar."""

import cv2
import numpy as np
import torch
class GradCAM:
    def __init__(self,model,target_layer):
        self.model=model
        self.target_layer=target_layer
        self.gradients=None

        target_layer.register_forward_hook(self.save_activation)

        target_layer.register_backward_hook(self.save_gradient)

    def save_action(self,module,input,output):
            self.activation=output

    def save_gradient(self,grad_input,grad_output):
            self.gradients=grad_output
