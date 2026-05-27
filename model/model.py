import torch
import torch.nn as nn
from . import blocks


class DualNet(nn.Module):
    def __init__(self, config):
        super(DualNet, self).__init__()
        self.hsvTransformer = blocks.RGB_HSV()
        self.Conv33 = torch.nn.Conv2d(in_channels=3, out_channels=int(config["conv1_dim"]), kernel_size=3, stride=1,
                                      padding=1)
        self.SFE = blocks.SFE(int(config["conv1_dim"]), int(config["unet_outdim"]))
        self.CFE = blocks.CFE(int(config["conv1_dim"]), int(config["embed_dim"]), int(config["out_dim"]))
        self.atten1 = blocks.BQAM()
        self.atten2 = blocks.BQAM()
        self.Reg_S = blocks.Regreesion()
        self.Reg_C = blocks.Regreesion()

    def forward(self, img):
        hsv = self.hsvTransformer.bgr_to_hsv(img)
        hs = hsv[:, 1:, :, :]
        v = hsv[:, :1, :, :]
        Frgb = self.Conv33(img)

        Fs, Fs_ = self.SFE(Frgb, v)
        Fc, Fc_ = self.CFE(Frgb, hs)

        v_feature = self.atten1(Fs, Fc_)
        hs_feature = self.atten2(Fc, Fs_)

        Qs = self.Reg_S(v_feature)
        Qc = self.Reg_C(hs_feature)

        return Qs + Qc, Fc_, Fs_, Fc, Fs


if __name__ == '__main__':
    config = {
        "conv1_dim": 12,
        "unet_outdim": 16,
        "embed_dim": 8,
        "out_dim": 16
    }
    m = DualNet(config)
    img = torch.randn(size=(1, 3, 256, 256))
    y = m(img)
    print(y)