"""Optional pretrained object detection. Weights load only at explicit construction."""

import hashlib
from pathlib import Path


class _Detector:
    def __init__(self, name, constructor, weights, threshold, device, **options):
        import torch

        from .execution import _device

        self.device = _device(device)
        if not 0 <= threshold <= 1:
            raise ValueError("Invalid confidence threshold")
        self.threshold = float(threshold)
        self.name = name
        self.options = options
        w = weights
        self.model = (
            constructor(weights=w, progress=False, **options).to(self.device).eval()
        )
        self.labels = w.meta["categories"]
        self.weights = hashlib.sha256(
            (
                Path(torch.hub.get_dir()) / "checkpoints" / w.url.split("/")[-1]
            ).read_bytes()
        ).hexdigest()

    def __call__(self, images):
        import torch

        if (
            images.device != self.device
            or images.dtype != torch.uint8
            or images.ndim != 4
            or images.shape[1] != 3
        ):
            raise ValueError("Expected uint8 NCHW RGB tensor on detector device")
        with torch.inference_mode():
            predictions = self.model(list(images.float().div_(255).unbind()))
        return [
            [
                {"label": self.labels[code], "confidence": conf, "bbox": box}
                for code, conf, box in zip(
                    det["labels"].tolist(),
                    det["scores"].tolist(),
                    det["boxes"].tolist(),
                    strict=True,
                )
                if conf >= self.threshold
            ]
            for det in predictions
        ]

    def identity(self, *, batch_size=12):
        import torch
        import torchcodec
        import torchvision

        return {
            "model": self.name,
            "version": self.weights,
            "pipeline": {
                "torch": str(torch.__version__),
                "torchvision": torchvision.__version__,
                "torchcodec": torchcodec.__version__,
                "threshold": self.threshold,
                "device": str(self.device),
                "order": "NCHW",
                "batch_size": batch_size,
                "preprocess": "rgb8_div255",
                "threads": torch.get_num_threads(),
                **self.options,
            },
        }


class SSDLite(_Detector):
    """Frame-local SSDLite320 MobileNet V3 Large. Input is uint8 NCHW RGB."""

    def __init__(self, *, threshold=0.5, device="cpu"):
        from torchvision.models.detection import (
            SSDLite320_MobileNet_V3_Large_Weights,
            ssdlite320_mobilenet_v3_large,
        )

        super().__init__(
            "ssdlite320_mobilenet_v3_large",
            ssdlite320_mobilenet_v3_large,
            SSDLite320_MobileNet_V3_Large_Weights.DEFAULT,
            threshold,
            device,
        )


class FasterRCNN(_Detector):
    """Optional second detector for comparison at a larger image scale."""

    def __init__(self, *, threshold=0.5, device="cpu"):
        from torchvision.models.detection import (
            FasterRCNN_ResNet50_FPN_V2_Weights,
            fasterrcnn_resnet50_fpn_v2,
        )

        super().__init__(
            "fasterrcnn_resnet50_fpn_v2",
            fasterrcnn_resnet50_fpn_v2,
            FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT,
            threshold,
            device,
            min_size=480,
            max_size=864,
        )
