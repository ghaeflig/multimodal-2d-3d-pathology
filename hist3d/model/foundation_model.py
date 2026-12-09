import torch
from torchvision import transforms
from torchvision.transforms import v2
from transformers import AutoModel


class PretrainedModel:
    def __init__(self, weights_path, name):
        """
        Args:
            weights_path (str): Path to the model weights.
            name (str): Name of the pretrained model.
        """
        super().__init__()
        self.weights_path = weights_path
        self.name = name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def load(self):
        """Load the pretrained model and set it to the correct device to be ready to do inference."""
        pass

    def make_transform(self, resize_size: int = 224):
        """Default 2D preprocessing (fallback): resize to `resize_size` + ImageNet normalization.

        Maps a uint8 HxWxC image to a normalized CHW float tensor -- the make_transform contract
        used by the 2D embedders. This is the generic ViT/CNN preprocessing (224 px, ImageNet
        mean/std); models with a documented, model-specific transform override it.
        """
        return transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize((resize_size, resize_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )


class DinoV3(PretrainedModel):
    def __init__(self, weights_path="facebook/dinov3-vits16plus-pretrain-lvd1689m"):
        super().__init__(weights_path, name="DinoV3")

    def load(self):
        model = AutoModel.from_pretrained(self.weights_path)
        model = model.to(self.device)

        # Get input size from model config
        if hasattr(model, "config"):
            self.image_size = getattr(model.config, "image_size", 224)
            self.patch_size = getattr(model.config, "patch_size", 16)
            print(f"DINOv3 loaded - Image size: {self.image_size}, Patch size: {self.patch_size}")
        else:
            # Default for ViT-S/16
            self.image_size = 224
            self.patch_size = 16
            print(f"DINOv3 using default - Image size: {self.image_size}, Patch size: {self.patch_size}")

        return model

    def get_input_size(self):
        """Return expected input size. Default 224 for ViT-S/16."""
        return getattr(self, "image_size", 224)

    def make_transform(self, resize_size: int = None):
        """
        Create transform for DINOv3 preprocessing.

        Args:
            resize_size: Target size. If None, uses model's default input size.
        """
        if resize_size is None:
            resize_size = self.get_input_size()

        to_tensor = v2.ToImage()
        resize = v2.Resize((resize_size, resize_size), antialias=True)
        to_float = v2.ToDtype(torch.float32, scale=True)
        normalize = v2.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        )
        return v2.Compose([to_tensor, resize, to_float, normalize])
