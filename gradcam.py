import os
import sys
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.target_layer.register_forward_hook(self.save_activations)
        self.target_layer.register_backward_hook(self.save_gradients)
    def save_activations(self, module, input, output):
        self.activations = output
    def save_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]
    def __call__(self, input_tensor, target_class=None):
        self.model.eval()
        output = self.model(input_tensor)
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        self.model.zero_grad()
        output[:, target_class].backward()
        gradients = self.gradients
        activations = self.activations
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = cam - cam.min()
        cam = cam / cam.max()
        return cam, target_class

def overlay_cam_on_image(image, cam):
    cam = F.interpolate(cam, size=image.size()[-2:], mode='bilinear', align_corners=False)
    cam = cam.squeeze().cpu().numpy()
    
    heatmap = cm.jet(cam)
    heatmap = heatmap[:, :, :3]
    
    image_np = image.squeeze().cpu().numpy()
    image_np = (image_np - image_np.min()) / (image_np.max() - image_np.min())
    image_np = image_np.transpose(1, 2, 0)
    
    overlay = heatmap * 0.5 + image_np * 0.5
    
    return image_np, heatmap, overlay

def generate_gradcam():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from models import CustomCNN
    from data import CLASSES
    
    log_file = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gradcam_log.txt'), 'w')
    
    def log(msg):
        print(msg)
        log_file.write(msg + '\n')
        log_file.flush()
    
    log("Step 1: Loading model...")
    model = CustomCNN(num_classes=6)
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'CustomCNN', 'best_model.pth')
    
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location='cpu'))
        log("Loaded model from " + model_path)
    else:
        log("Model not found at " + model_path)
        log_file.close()
        return
    
    log("Step 2: Finding target layer...")
    target_layer = None
    for layer in model.conv_layers:
        if isinstance(layer, nn.Conv2d):
            target_layer = layer
            log("Found Conv2d layer: " + str(layer))
    
    if target_layer is None:
        log("No Conv2d layer found")
        log_file.close()
        return
    
    log("Target layer: " + str(target_layer))
    
    gradcam = GradCAM(model, target_layer)
    
    log("Step 3: Finding test image...")
    test_image_path = None
    train_images_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'train', 'images')
    
    for root, dirs, files in os.walk(train_images_dir):
        for f in files:
            if f.endswith('.jpg') or f.endswith('.bmp'):
                test_image_path = os.path.join(root, f)
                log("Found image: " + test_image_path)
                break
        if test_image_path:
            break
    
    if not test_image_path:
        log("No test images found")
        log_file.close()
        return
    
    log("Using test image: " + test_image_path)
    
    log("Step 4: Preprocessing image...")
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    image = Image.open(test_image_path).convert('RGB')
    input_tensor = transform(image).unsqueeze(0)
    
    log("Step 5: Generating Grad-CAM...")
    cam, predicted_class = gradcam(input_tensor)
    
    log("Predicted class: " + CLASSES[predicted_class])
    
    log("Step 6: Creating visualization...")
    original_image, heatmap, overlay = overlay_cam_on_image(input_tensor, cam)
    
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].imshow(original_image)
    axes[0].set_title('Original - ' + CLASSES[predicted_class])
    axes[0].axis('off')
    
    axes[1].imshow(heatmap)
    axes[1].set_title('Grad-CAM Heatmap')
    axes[1].axis('off')
    
    axes[2].imshow(overlay)
    axes[2].set_title('Overlay Result')
    axes[2].axis('off')
    
    save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'gradcam')
    os.makedirs(save_dir, exist_ok=True)
    
    output_path = os.path.join(save_dir, 'gradcam_result.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    log("Step 7: Done!")
    log("Grad-CAM result saved to " + output_path)
    
    log_file.close()

if __name__ == '__main__':
    try:
        generate_gradcam()
    except Exception as e:
        log_file = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gradcam_log.txt'), 'w')
        log_file.write("Error occurred: " + str(e) + "\n")
        import traceback
        log_file.write(traceback.format_exc())
        log_file.close()