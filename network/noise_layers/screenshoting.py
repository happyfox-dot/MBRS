import torch.nn as nn
import torch
import kornia
import kornia.geometry.transform as K
import math

def _compute_translation_matrix(translation: torch.Tensor) -> torch.Tensor:
    """Computes affine matrix for translation."""
    matrix: torch.Tensor = torch.eye(
        3, device=translation.device, dtype=translation.dtype)
    matrix = matrix.repeat(translation.shape[0], 1, 1)

    dx, dy = torch.chunk(translation, chunks=2, dim=-1)
    matrix[..., 0, 2:3] += dx
    matrix[..., 1, 2:3] += dy
    return matrix

def _compute_tensor_center(tensor: torch.Tensor) -> torch.Tensor:
    """Computes the center of tensor plane for (H, W), (C, H, W) and (B, C, H, W)."""
    assert 2 <= len(tensor.shape) <= 4, f"Must be a 3D tensor as HW, CHW and BCHW. Got {tensor.shape}."
    height, width = tensor.shape[-2:]
    center_x: float = float(width - 1) / 2
    center_y: float = float(height - 1) / 2
    center: torch.Tensor = torch.tensor(
        [center_x, center_y],
        device=tensor.device, dtype=tensor.dtype)
    return center

def _compute_scaling_matrix(scale: torch.Tensor,
                            center: torch.Tensor) -> torch.Tensor:
    """Computes affine matrix for scaling."""
    angle: torch.Tensor = torch.zeros(scale.shape[0], device=scale.device, dtype=scale.dtype)
    matrix: torch.Tensor = K.get_rotation_matrix2d(center, angle, scale)
    return matrix

def _compute_rotation_matrix(angle: torch.Tensor,
                             center: torch.Tensor) -> torch.Tensor:
    """Computes a pure affine rotation matrix."""
    scale: torch.Tensor = torch.ones((angle.shape[0], 2), device=angle.device, dtype=angle.dtype)
    matrix: torch.Tensor = K.get_rotation_matrix2d(center, angle, scale)
    return matrix

def translate(image,device,d=8):
    is_unbatched: bool = image.ndimension() == 3
    if is_unbatched:
        image = torch.unsqueeze(image, dim=0)

    b, _, h, w = image.shape
    trans = torch.empty((b, 2), device=device, dtype=image.dtype).uniform_(-d, d)
    matrix = _compute_translation_matrix(trans)[..., :2, :3]
    data_warp: torch.Tensor = K.warp_affine(image, matrix, dsize=(h, w), padding_mode='border')

    if is_unbatched:
        data_warp = torch.squeeze(data_warp, dim=0)

    return data_warp

def rotate(image,device,d=8):
    is_unbatched: bool = image.ndimension() == 3
    if is_unbatched:
        image = torch.unsqueeze(image, dim=0)

    b, _, h, w = image.shape
    angle = torch.empty((b,), device=device, dtype=image.dtype).uniform_(-d, d)
    center = torch.tensor([(w - 1) / 2, (h - 1) / 2], device=device, dtype=image.dtype).expand(b, -1)
    rotation_matrix: torch.Tensor = _compute_rotation_matrix(angle, center)
    matrix = rotation_matrix[..., :2, :3]
    data_warp: torch.Tensor = K.warp_affine(image, matrix, dsize=(h, w), padding_mode='border')

    if is_unbatched:
        data_warp = torch.squeeze(data_warp, dim=0)

    return data_warp

def perspective(image,device,d=8):
    # the source points are the region to crop corners
    is_unbatched: bool = image.ndimension() == 3
    if is_unbatched:
        image = torch.unsqueeze(image, dim=0)

    b, _, h, w = image.shape
    base = torch.tensor([
        [0.0, 0.0],
        [w - 1.0, 0.0],
        [w - 1.0, h - 1.0],
        [0.0, h - 1.0],
    ], device=device, dtype=image.dtype).unsqueeze(0).expand(b, -1, -1)

    offsets = torch.empty((b, 4, 2), device=device, dtype=image.dtype).uniform_(-d, d)
    points_src = base
    points_dst = base + offsets

    try:
        M: torch.Tensor = K.get_perspective_transform(points_src.contiguous(), points_dst.contiguous())
    except RuntimeError:
        # 如果求解失败，退化为恒等透视以保持训练不中断
        M = torch.eye(3, device=device, dtype=image.dtype).unsqueeze(0).repeat(b, 1, 1)
    data_warp: torch.Tensor = K.warp_perspective(image.float(), M, dsize=(h, w))

    if is_unbatched:
        data_warp = torch.squeeze(data_warp, dim=0)

    return data_warp

def Light_Distortion(mode: int, embed_image: torch.Tensor) -> torch.Tensor:
    device, dtype = embed_image.device, embed_image.dtype
    b, c, h, w = embed_image.shape

    a = 0.7 + torch.rand(1, device=device, dtype=dtype) * 0.2
    b_val = 1.1 + torch.rand(1, device=device, dtype=dtype) * 0.2

    if mode == 0:
        grad = torch.linspace(b_val.item(), a.item(), steps=h, device=device, dtype=dtype).view(1, 1, h, 1)
        mask = grad.expand(b, c, h, w)
        direction = int(torch.randint(0, 4, (1,), device=device))
        mask = torch.rot90(mask, k=direction, dims=(2, 3))
    else:
        center_x = torch.rand((b, 1, 1, 1), device=device, dtype=dtype) * (w - 1)
        center_y = torch.rand((b, 1, 1, 1), device=device, dtype=dtype) * (h - 1)
        ys = torch.arange(h, device=device, dtype=dtype).view(1, 1, h, 1)
        xs = torch.arange(w, device=device, dtype=dtype).view(1, 1, 1, w)
        dist = torch.sqrt((ys - center_y) ** 2 + (xs - center_x) ** 2)

        corners = torch.stack([
            torch.sqrt(center_x ** 2 + center_y ** 2),
            torch.sqrt((center_x - (w - 1)) ** 2 + center_y ** 2),
            torch.sqrt(center_x ** 2 + (center_y - (h - 1)) ** 2),
            torch.sqrt((center_x - (w - 1)) ** 2 + (center_y - (h - 1)) ** 2),
        ], dim=0)
        max_len = corners.max(dim=0).values.clamp(min=1e-6)
        mask = (dist / max_len) * (a - b_val) + b_val
        mask = mask.expand(-1, c, -1, -1)

    return mask


def Moire_Distortion(embed_image: torch.Tensor) -> torch.Tensor:
    device, dtype = embed_image.device, embed_image.dtype
    b, c, h, w = embed_image.shape

    theta = torch.rand((b, c), device=device, dtype=dtype) * 180.0
    center_x = torch.rand((b, c), device=device, dtype=dtype) * w
    center_y = torch.rand((b, c), device=device, dtype=dtype) * h

    ys = (torch.arange(h, device=device, dtype=dtype) + 1.0).view(1, 1, h, 1)
    xs = (torch.arange(w, device=device, dtype=dtype) + 1.0).view(1, 1, 1, w)

    cx = center_x.unsqueeze(-1).unsqueeze(-1)
    cy = center_y.unsqueeze(-1).unsqueeze(-1)
    ang = theta.unsqueeze(-1).unsqueeze(-1) * math.pi / 180.0

    z1 = 0.5 + 0.5 * torch.cos(2 * math.pi * torch.sqrt((ys - cy) ** 2 + (xs - cx) ** 2))
    z2 = 0.5 + 0.5 * torch.cos(torch.cos(ang) * xs + torch.sin(ang) * ys)
    z = torch.minimum(z1, z2)
    return (z + 1.0) / 2.0

class ScreenShooting(nn.Module):

    def __init__(self):
        super(ScreenShooting, self).__init__()

    def forward(self, embed_image):
        if isinstance(embed_image, (list, tuple)):
            embed_image = embed_image[0]
        noised_image = torch.zeros_like(embed_image)
        device = embed_image.device

        # perspective transform
        noised_image = perspective(embed_image,device,2)

        # Light Distortion
        mode = int(torch.randint(0, 2, (1,), device=device))
        L = Light_Distortion(mode, embed_image)

        # Moire Distortion
        Z = Moire_Distortion(embed_image) * 2 - 1
        noised_image = noised_image * L * 0.85 + Z * 0.15

        #Gaussian noise
        noised_image = noised_image + (0.001 ** 0.5) * torch.randn_like(noised_image) 

        return noised_image

class Identity(nn.Module):

    def __init__(self):
        super(Identity, self).__init__()

    def forward(self, embed_image):
        # 处理列表输入的情况
        if isinstance(embed_image, (list, tuple)):
            embed_image = embed_image[0]
        return embed_image