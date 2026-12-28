"""Optional pretrained object detection. Weights load only at explicit construction."""

import hashlib
from pathlib import Path


class SSDLite:
    """Frame-local SSDLite320 MobileNet V3 Large. Input is uint8 NCHW RGB."""

    def __init__(self, *, threshold=0.5, device="cpu"):
        import torch
        from torchvision.models.detection import (
            SSDLite320_MobileNet_V3_Large_Weights,
            ssdlite320_mobilenet_v3_large,
        )

        from .execution import _device

        self.device = _device(device)
        if not 0 <= threshold <= 1:
            raise ValueError("Invalid confidence threshold")
        self.threshold = float(threshold)
        w = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
        self.model = (
            ssdlite320_mobilenet_v3_large(weights=w, progress=False)
            .to(self.device)
            .eval()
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
            "model": "ssdlite320_mobilenet_v3_large",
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
            },
        }
