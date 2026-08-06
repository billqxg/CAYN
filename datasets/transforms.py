import torch
import warnings
from collections.abc import Sequence
from typing import List, Optional, Tuple

import torch
from torch import Tensor

from torchvision.transforms import functional_pil as F_pil, functional_tensor as F_t
from torchvision.transforms.transforms import _log_api_usage_once
from torchvision.transforms.functional import _interpolation_modes_from_int, InterpolationMode, get_dimensions, pil_modes_mapping

import numpy as np
from torchvision.transforms import Compose, ToTensor, Normalize, functional, InterpolationMode
BICUBIC = InterpolationMode.BICUBIC


# longside resize before (square) padding
def get_custom_preprocess(image_size, pad_divisor=32):
    return Compose([
        CustomResize(image_size, interpolation=BICUBIC, mode="longside"),
        CustomPad(size_divisor=pad_divisor, pad_to_square=True),
        _convert_image_to_rgb,
        ToTensor(),
        Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    ])


def _convert_image_to_rgb(image):
    return image.convert("RGB")


def square_pad(image):
    w, h = image.size
    if h > w:
        padded = functional.pad(image, (0, 0, h - w, 0), fill=0)
    elif h < w:
        padded = functional.pad(image, (0, 0, 0, w - h), fill=0)
    else:
        padded = image
    return padded
    

class CustomPad(torch.nn.Module):
    """Custom Pad"""
    def __init__(self, size_divisor=None, pad_to_square=False):
        super().__init__()
        self.size_divisor = size_divisor
        self.pad_to_square = pad_to_square

    def forward(self, img):
        if self.size_divisor is not None:
            wh = np.array(img.size)
            new_wh = np.ceil(wh / self.size_divisor).astype(np.int32) * self.size_divisor
            img = functional.pad(img, (0, 0, new_wh[0] - wh[0], new_wh[1] - wh[1]), fill=0)
        if self.pad_to_square:
            img = square_pad(img)
        return img
        
        
class CustomResize(torch.nn.Module):
    """Custom torchvision.transforms.Resize"""

    def __init__(self, size, interpolation=InterpolationMode.BILINEAR, max_size=None, antialias=None, mode="shortside"):
        super().__init__()
        _log_api_usage_once(self)
        if not isinstance(size, (int, Sequence)):
            raise TypeError(f"Size should be int or sequence. Got {type(size)}")
        if isinstance(size, Sequence) and len(size) not in (1, 2):
            raise ValueError("If size is a sequence, it should have 1 or 2 values")
        self.size = size
        self.max_size = max_size

        # Backward compatibility with integer value
        if isinstance(interpolation, int):
            warnings.warn(
                "Argument 'interpolation' of type int is deprecated since 0.13 and will be removed in 0.15. "
                "Please use InterpolationMode enum."
            )
            interpolation = _interpolation_modes_from_int(interpolation)

        self.interpolation = interpolation
        self.antialias = antialias
        assert mode in ["shortside", "longside"]
        self.mode = mode

    def forward(self, img):
        """
        Args:
            img (PIL Image or Tensor): Image to be scaled.

        Returns:
            PIL Image or Tensor: Rescaled image.
        """
        if self.mode == "shortside":
            functional.resize(img, self.size, self.interpolation, self.max_size, self.antialias)
        else:
            return resize(img, self.size, self.interpolation, self.max_size, self.antialias)

    def __repr__(self) -> str:
        detail = f"(size={self.size}, interpolation={self.interpolation.value}, max_size={self.max_size}, antialias={self.antialias})"
        return f"{self.__class__.__name__}{detail}"
    

def resize(
    img: Tensor,
    size: List[int],
    interpolation: InterpolationMode = InterpolationMode.BILINEAR,
    max_size: Optional[int] = None,
    antialias: Optional[bool] = None,
) -> Tensor:
    if not torch.jit.is_scripting() and not torch.jit.is_tracing():
        _log_api_usage_once(resize)
    # Backward compatibility with integer value
    if isinstance(interpolation, int):
        warnings.warn(
            "Argument 'interpolation' of type int is deprecated since 0.13 and will be removed in 0.15. "
            "Please use InterpolationMode enum."
        )
        interpolation = _interpolation_modes_from_int(interpolation)

    if not isinstance(interpolation, InterpolationMode):
        raise TypeError("Argument interpolation should be a InterpolationMode")

    if isinstance(size, (list, tuple)):
        if len(size) not in [1, 2]:
            raise ValueError(
                f"Size must be an int or a 1 or 2 element tuple/list, not a {len(size)} element tuple/list"
            )
        if max_size is not None and len(size) != 1:
            raise ValueError(
                "max_size should only be passed if size specifies the length of the smaller edge, "
                "i.e. size should be an int or a sequence of length 1 in torchscript mode."
            )

    _, image_height, image_width = get_dimensions(img)
    if isinstance(size, int):
        size = [size]
    output_size = _compute_resized_output_size((image_height, image_width), size, max_size)

    if (image_height, image_width) == output_size:
        return img

    if not isinstance(img, torch.Tensor):
        if antialias is not None and not antialias:
            warnings.warn("Anti-alias option is always applied for PIL Image input. Argument antialias is ignored.")
        pil_interpolation = pil_modes_mapping[interpolation]
        return F_pil.resize(img, size=output_size, interpolation=pil_interpolation)

    return F_t.resize(img, size=output_size, interpolation=interpolation.value, antialias=antialias)


def _compute_resized_output_size(
    image_size: Tuple[int, int], size: List[int], max_size: Optional[int] = None
) -> List[int]:
    if len(size) == 1:  # specified size only for the smallest edge
        h, w = image_size
        short, long = (w, h) if w <= h else (h, w)

        requested_new_long = size if isinstance(size, int) else size[0]
        new_short, new_long = int(requested_new_long * short / long), requested_new_long

        new_w, new_h = (new_short, new_long) if w <= h else (new_long, new_short)
    else:  # specified both h and w
        new_w, new_h = size[1], size[0]
    return [new_h, new_w]
