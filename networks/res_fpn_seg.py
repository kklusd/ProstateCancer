import torch
import torch.nn as nn
from .resnet2d import resnet18, resnet34
import torch.nn.functional as F

class ResFpnSeg(nn.Module):
    def __init__(self, img_size, d_model=256, backbone="resnet18", out_channels=3):
        super(ResFpnSeg, self).__init__()
        self.img_size = img_size
        self.out_channels = out_channels
        self.backbone = backbone
        self.d_model = d_model
        if self.backbone == "resnet18":
            self.fea_channel_ls = [64, 128, 256, 512]
            self.resnet = resnet18(in_channels=3)
        else:
            self.fea_channel_ls = [64, 128, 256, 512]
            self.resnet = resnet34(in_channels=3)

        self.neck = FPN(self.fea_channel_ls, d_model=self.d_model)
        self.conv_s0 = nn.Conv2d(
                self.d_model, self.d_model // 8, kernel_size=1, stride=1
            )
        self.conv_s1 = nn.Conv2d(
                self.d_model, self.d_model // 4, kernel_size=1, stride=1
            )
        self.output_upscaling = nn.Sequential(
            nn.ConvTranspose2d(
                self.d_model, self.d_model // 4, kernel_size=2, stride=2
            ),
            LayerNorm2d(self.d_model // 4),
            nn.GELU(),
            nn.ConvTranspose2d(
                self.d_model // 4, self.d_model // 8, kernel_size=2, stride=2
            ),
            nn.GELU(),
        )
        self.conv_final = nn.Sequential(nn.Conv2d(in_channels=self.d_model // 8, out_channels= self.d_model // 8,
                                    kernel_size=1, stride=1, padding=0),
                                    LayerNorm2d(self.d_model // 8),
                                    nn.GELU(),
                                    nn.Conv2d(in_channels=self.d_model // 8, out_channels=self.out_channels,
                                              kernel_size=1, stride=1, padding=0))

    def forward(self, img):
        img = img.unsqueeze(1).repeat(1, 3, 1, 1)
        feature_set = self.resnet(img)
        feat_s0, feat_s1, feat_s2 = self.neck(feature_set)
        feat_s1 = self.conv_s1(feat_s1)
        feat_s0 = self.conv_s0(feat_s0)
        dc1, ln1, act1, dc2, act2 = self.output_upscaling
        upscaled_embedding = act1(ln1(dc1(feat_s2) + feat_s1))
        upscaled_embedding = act2(dc2(upscaled_embedding) + feat_s0)
        mask_logits = self.conv_final(upscaled_embedding)
        mask_logits = F.interpolate(
                    mask_logits,
                    size=(self.img_size, self.img_size),
                    mode="bilinear",
                    align_corners=False,
                    antialias=False,
                )
        mask_logits = torch.clamp(mask_logits, -32.0, 32.0)
        return mask_logits

class LayerNorm2d(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x

class FPN(nn.Module):
 
    def __init__(self, channel_ls, d_model=256):
        super(FPN, self).__init__()
        self.d_model = d_model
        self.channel_ls = channel_ls
        # Top layer
        self.toplayer = nn.Conv2d(self.channel_ls[-1], self.d_model, kernel_size=1, stride=1, padding=0)  # Reduce channels
 
        # Smooth layers
        self.smooth1 = nn.Conv2d(self.d_model, self.d_model, kernel_size=3, stride=1, padding=1)
        self.smooth2 = nn.Conv2d(self.d_model, self.d_model, kernel_size=3, stride=1, padding=1)
        self.smooth3 = nn.Conv2d(self.d_model, self.d_model, kernel_size=3, stride=1, padding=1)
 
        # Lateral layers
        self.latlayer1 = nn.Conv2d(self.channel_ls[-2], self.d_model, kernel_size=1, stride=1, padding=0)
        self.latlayer2 = nn.Conv2d(self.channel_ls[-3], self.d_model, kernel_size=1, stride=1, padding=0)
        self.latlayer3 = nn.Conv2d(self.channel_ls[-4], self.d_model, kernel_size=1, stride=1, padding=0)
 
    def _upsample(self, x, h, w):    # upsample use 'bilinear' interpolate
        return F.interpolate(x, size=(h, w), mode='bilinear', align_corners=True)
 
 
    def _upsample_add(self, x, y):
        '''Upsample and add two feature maps.
        Args:
          x: (Variable) top feature map to be upsampled.
          y: (Variable) lateral feature map.
        Returns:
          (Variable) added feature map.
        Note in PyTorch, when input size is odd, the upsampled feature map
        with `F.upsample(..., scale_factor=2, mode='nearest')`
        maybe not equal to the lateral feature map size.
        e.g.
        original input size: [N,_,15,15] ->
        conv2d feature map size: [N,_,8,8] ->
        upsampled feature map size: [N,_,16,16]
        So we choose bilinear upsample which supports arbitrary output sizes.
        '''
        _,_,H,W = y.size()
        return F.interpolate(x, size=(H,W), mode='bilinear', align_corners=True) + y
 
 
    def forward(self, feature_set):
        f_2, f_3, f_4, f_5 = feature_set
        # Top-down
        p5 = self.toplayer(f_5)
        p4 = self._upsample_add(p5, self.latlayer1(f_4))
        p3 = self._upsample_add(p4, self.latlayer2(f_3))
        p2 = self._upsample_add(p3, self.latlayer3(f_2))
 
        # Smooth
        p4 = self.smooth1(p4)
        p3 = self.smooth2(p3)
        p2 = self.smooth3(p2)
 
        return p2, p3, p4
