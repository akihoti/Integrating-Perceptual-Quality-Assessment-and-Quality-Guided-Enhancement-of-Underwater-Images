import torch
import torch.nn as nn


class RGB_HSV(nn.Module):
    def __init__(self, eps=1e-8):
        super(RGB_HSV, self).__init__()
        self.eps = eps

    def bgr_to_hsv(self, img):
        """
        将BGR格式的图像转换为HSV格式
        输入: img (B, 3, H, W) - BGR格式，值域任意（通常为[0, 1]）
        输出: hsv (B, 3, H, W) - HSV格式，H和S在[0,1]，V与输入值域一致
        """
        B, G, R = img[:, 0], img[:, 1], img[:, 2]

        max_val = torch.max(torch.max(B, G), R)
        min_val = torch.min(torch.min(B, G), R)
        delta = max_val - min_val + self.eps

        hue = torch.zeros_like(max_val)

        hue = torch.where(
            (max_val == B) & (delta > self.eps),
            4.0 + (R - G) / delta,
            hue
        )

        hue = torch.where(
            (max_val == G) & (delta > self.eps),
            2.0 + (B - R) / delta,
            hue
        )

        hue = torch.where(
            (max_val == R) & (delta > self.eps),
            (G - B) / delta % 6.0,
            hue
        )

        hue = hue / 12.0

        saturation = delta / (max_val + self.eps)
        saturation = torch.where(max_val == 0, torch.zeros_like(saturation), saturation)

        value = max_val

        hue = hue.unsqueeze(1)
        saturation = saturation.unsqueeze(1)
        value = value.unsqueeze(1)
        hsv = torch.cat([hue, saturation, value], dim=1)
        return hsv


class BQAM(nn.Module):
    def __init__(self):
        super(BQAM, self).__init__()
        self.linear_map1 = nn.Sequential(
            nn.Conv2d(in_channels=16, out_channels=8, kernel_size=2, stride=2),
            nn.ReLU(),
            nn.Conv2d(in_channels=8, out_channels=3, kernel_size=2, stride=2)

        )
        self.linear_map2 = nn.Sequential(
            nn.Conv2d(in_channels=16, out_channels=8, kernel_size=2, stride=2),
            nn.ReLU(),
            nn.Conv2d(in_channels=8, out_channels=3, kernel_size=2, stride=2)

        )
        self.normal1 = nn.BatchNorm2d(num_features=3)
        self.normal2 = nn.BatchNorm2d(num_features=3)
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=3, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(in_channels=3, out_channels=3, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(in_channels=3, out_channels=3, kernel_size=3, stride=1, padding=1)
        self.conv4 = nn.Conv2d(in_channels=3, out_channels=3, kernel_size=3, stride=1, padding=1)
        self.sig = nn.Sigmoid()

    def forward(self, x, y):
        x = self.linear_map1(x)
        y = self.linear_map2(y)
        norm_x = self.conv1(self.normal1(x))
        norm_y = self.conv2(self.normal2(y))
        feature_x = self.conv3(x)
        feature_y = self.conv4(y)
        norm_x = torch.matmul(norm_x, norm_y.transpose(2, 3))
        norm_y = self.sig(norm_x)
        norm_x = self.sig(norm_x.transpose(2, 3))
        feature_x = torch.matmul(feature_x, norm_x)
        feature_y = torch.matmul(feature_y, norm_y)
        f_y = feature_x + y
        f_x = feature_y + x

        return torch.cat((f_x, f_y), dim=1)


class Regreesion(nn.Module):
    def __init__(self):
        super(Regreesion, self).__init__()
        self.conv_1 = nn.Conv2d(in_channels=6, out_channels=1, kernel_size=2, stride=2)
        self.flatten = nn.Flatten(start_dim=1)
        self.linear = nn.Linear(in_features=1024, out_features=1)

    def forward(self, x):
        x = self.conv_1(x)
        x = self.flatten(x)
        x = self.linear(x)
        return x


class VSB(nn.Module):
    def __init__(self, conv1_dim, unet_outdim):
        super(VSB, self).__init__()
        self.block_1 = nn.Sequential(
            nn.Conv2d(in_channels=conv1_dim + 1, out_channels=32, kernel_size=3, stride=1, padding=1),
        )
        self.maxp_1 = nn.MaxPool2d(kernel_size=2, stride=2, )
        self.avgp_1 = nn.AvgPool2d(kernel_size=2, stride=2, )
        self.block_2 = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1),
        )
        self.mid = nn.Sequential(
            nn.Conv2d(in_channels=128, out_channels=64, kernel_size=1, stride=1),
            nn.LeakyReLU()
        )
        self.block_3 = nn.Sequential(
            nn.ConvTranspose2d(in_channels=192, out_channels=64, kernel_size=4, stride=2, padding=1),
        )
        self.block_4 = nn.Sequential(
            nn.ConvTranspose2d(in_channels=128, out_channels=unet_outdim, kernel_size=4, stride=2,
                               padding=1),
            nn.LeakyReLU()
        )

    def forward(self, x):
        unet_b1feature = torch.cat((self.maxp_1(self.block_1(x)), self.avgp_1(self.block_1(x))), dim=1)
        unet_b2feature = torch.cat(
            (self.maxp_1(self.block_2(unet_b1feature)), self.avgp_1(self.block_2(unet_b1feature))), dim=1)

        unet_midfeature = self.mid(unet_b2feature)
        mix_midfeature = torch.cat((unet_midfeature, unet_b2feature), dim=1)
        up_feature1 = self.block_3(mix_midfeature)
        mix_midfeature = torch.cat((up_feature1, unet_b1feature), dim=1)
        up_feature2 = self.block_4(mix_midfeature)

        return up_feature2


class SFE(nn.Module):
    def __init__(self, conv1_dim, unet_outdim):
        super(SFE, self).__init__()
        self.VSB = VSB(conv1_dim, unet_outdim)
        self.conv = nn.Conv2d(in_channels=unet_outdim, out_channels=16, kernel_size=1, stride=1)
        self.relu = nn.ReLU()

    def forward(self, Frgb, v):
        x = torch.cat((Frgb, v), dim=1)
        Fv = self.VSB(x)
        Fs = self.conv(Fv)
        F = self.relu(Fs)
        F_ = Fs - F
        return F, F_


class CFB(nn.Module):
    def __init__(self, embed_dim, out_dim, fft_norm='ortho'):
        super(CFB, self).__init__()
        self.conv_1 = torch.nn.Conv2d(in_channels=2, out_channels=embed_dim, kernel_size=3, stride=1, padding=1)

        self.conv_layer = torch.nn.Conv2d(embed_dim * 2, embed_dim * 2, 1, 1, 0)
        self.relu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

        self.conv_2 = torch.nn.Conv2d(in_channels=embed_dim, out_channels=out_dim, kernel_size=1, stride=1)

        self.fft_norm = fft_norm

    def forward(self, x):
        x = self.conv_1(x)
        batch = x.shape[0]

        r_size = x.size()
        # (batch, c, h, w/2+1, 2)
        fft_dim = (-2, -1)
        ffted = torch.fft.rfftn(x, dim=fft_dim, norm=self.fft_norm)

        ffted = torch.stack((ffted.real, ffted.imag), dim=-1)
        ffted = ffted.permute(0, 1, 4, 2, 3).contiguous()  # (batch, c, 2, h, w/2+1)
        ffted = ffted.view((batch, -1,) + ffted.size()[3:])

        ffted = self.conv_layer(ffted)  # (batch, c*2, h, w/2+1)
        ffted = self.relu(ffted)

        ffted = ffted.view((batch, -1, 2,) + ffted.size()[2:]).permute(0, 1, 3, 4,
                                                                       2).contiguous()  # (batch,c, t, h, w/2+1, 2)
        ffted = torch.complex(ffted[..., 0], ffted[..., 1])
        ifft_shape_slice = x.shape[-2:]

        output = torch.fft.irfftn(ffted, s=ifft_shape_slice, dim=fft_dim, norm=self.fft_norm)
        output = self.conv_2(output)

        return output


class CFE(nn.Module):
    def __init__(self, conv1_dim, embed_dim, out_dim):
        super(CFE, self).__init__()
        self.CFB = CFB(embed_dim=embed_dim, out_dim=out_dim)
        self.conv = nn.Conv2d(in_channels=conv1_dim + out_dim, out_channels=16, kernel_size=1, stride=1)
        self.relu = nn.ReLU()

    def forward(self, Frgb, hs):
        x = self.CFB(hs)
        Ff = torch.cat((x, Frgb), dim=1)
        Fc = self.conv(Ff)
        F = self.relu(Fc)
        F_ = Fc - F
        return F, F_

