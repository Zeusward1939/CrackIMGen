import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.networks.base_network import BaseNetwork
from models.networks.normalization import get_nonspade_norm_layer


class ConvEncoder(BaseNetwork):


    def __init__(self, opt):
        super().__init__()

        kw = 3
        pw = int(np.ceil((kw - 1.0) / 2))
        ndf = opt.ngf
        norm_layer = get_nonspade_norm_layer(opt, opt.norm_E)
        self.layer1 = norm_layer(nn.Conv2d(3, ndf, kw, stride=2, padding=pw))
        self.layer2 = norm_layer(nn.Conv2d(ndf * 1, ndf * 2, kw, stride=2, padding=pw))
        self.layer3 = norm_layer(nn.Conv2d(ndf * 2, ndf * 4, kw, stride=2, padding=pw))
        self.layer4 = norm_layer(nn.Conv2d(ndf * 4, ndf * 8, kw, stride=2, padding=pw))
        self.layer5 = norm_layer(nn.Conv2d(ndf * 8, ndf * 8, kw, stride=2, padding=pw))
        if opt.crop_size >= 256:
            self.layer6 = norm_layer(nn.Conv2d(ndf * 8, ndf * 8, kw, stride=2, padding=pw))

        self.so = s0 = 4
        self.fc_mu = nn.Linear(ndf * 8 * s0 * s0, 256)
        self.fc_var = nn.Linear(ndf * 8 * s0 * s0, 256)

        self.actvn = nn.LeakyReLU(0.2, False)
        self.opt = opt

    def forward(self, x):
        if x.size(2) != 256 or x.size(3) != 256:
            x = F.interpolate(x, size=(256, 256), mode='bilinear')

        x = self.layer1(x)
        x = self.layer2(self.actvn(x))
        x = self.layer3(self.actvn(x))
        x = self.layer4(self.actvn(x))
        x = self.layer5(self.actvn(x))
        if self.opt.crop_size >= 256:
            x = self.layer6(self.actvn(x))
        x = self.actvn(x)

        x = x.view(x.size(0), -1)
        mu = self.fc_mu(x)
        logvar = self.fc_var(x)

        return mu, logvar


class FeatureEncoder(BaseNetwork):


    @staticmethod
    def modify_commandline_options(parser, is_train):
        return parser

    def __init__(self, opt):
        super().__init__()
        self.output_nc = opt.feat_num
        self.label_region_count = None
        if getattr(opt, 'label_feat', False) and not getattr(opt, 'instance_feat', False):
            self.label_region_count = opt.label_nc + \
                (1 if getattr(opt, 'contain_dontcare_label', False) else 0)
        ngf = opt.nef
        norm_layer = get_nonspade_norm_layer(opt, opt.norm_E)

        model = [
            nn.ReflectionPad2d(3),
            norm_layer(nn.Conv2d(opt.output_nc, ngf, kernel_size=7, padding=0)),
            nn.ReLU(True)
        ]

        for i in range(opt.n_downsample_F):
            mult = 2 ** i
            model += [
                norm_layer(nn.Conv2d(ngf * mult, ngf * mult * 2,
                                     kernel_size=3, stride=2, padding=1)),
                nn.ReLU(True)
            ]

        for i in range(opt.n_downsample_F):
            mult = 2 ** (opt.n_downsample_F - i)
            model += [
                norm_layer(nn.ConvTranspose2d(ngf * mult, int(ngf * mult / 2),
                                              kernel_size=3, stride=2,
                                              padding=1, output_padding=1)),
                nn.ReLU(True)
            ]

        model += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(ngf, self.output_nc, kernel_size=7, padding=0),
            nn.Tanh()
        ]

        self.model = nn.Sequential(*model)

    def forward(self, image, target_map):
        if target_map.dim() == 3:
            target_map = target_map.unsqueeze(1)
        if target_map.dim() == 4 and target_map.size(1) != 1:
            target_map = target_map[:, :1]

        outputs = self.model(image)
        if target_map.size()[2:] != outputs.size()[2:]:
            target_map = F.interpolate(target_map.float(),
                                       size=outputs.size()[2:],
                                       mode='nearest')
        target_map = target_map.to(device=outputs.device)

        if self.label_region_count is not None:
            return self.average_label_regions(outputs, target_map)

        outputs_mean = outputs.clone()
        for b in range(outputs.size(0)):
            labels = torch.unique(target_map[b:b + 1])
            for label in labels:
                mask = target_map[b:b + 1] == label
                area = mask.float().sum()
                mean_feat = (outputs[b:b + 1] * mask.float()).sum(
                    dim=(2, 3), keepdim=True) / area
                outputs_mean[b:b + 1] = torch.where(
                    mask.expand_as(outputs_mean[b:b + 1]),
                    mean_feat.expand_as(outputs_mean[b:b + 1]),
                    outputs_mean[b:b + 1])

        return outputs_mean

    def average_label_regions(self, outputs, target_map):

        batch, channels, height, width = outputs.shape
        label_ids = target_map[:, 0].long()
        masks = F.one_hot(
            label_ids, num_classes=self.label_region_count).to(outputs.dtype)
        counts = masks.sum(dim=(1, 2)).clamp(min=1).unsqueeze(2)
        sums = torch.einsum('bchw,bhwk->bkc', outputs, masks)
        means = sums / counts
        flat_ids = label_ids.reshape(batch, -1, 1).expand(-1, -1, channels)
        flat_output = means.gather(1, flat_ids)
        return flat_output.transpose(1, 2).reshape(
            batch, channels, height, width)
