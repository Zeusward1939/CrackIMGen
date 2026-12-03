import torch
import torch.nn as nn
import torch.nn.functional as F
from models.networks.base_network import BaseNetwork
from models.networks.normalization import get_nonspade_norm_layer
from models.networks.architecture import ResnetBlock as ResnetBlock
from models.networks.architecture import SPADEResnetBlock as SPADEResnetBlock
from models.networks.architecture import StyleSPADEResnetBlock as StyleSPADEResnetBlock


class SPADEGenerator(BaseNetwork):
    @staticmethod
    def modify_commandline_options(parser, is_train):
        parser.set_defaults(norm_G='spectralspadesyncbatch3x3')
        parser.add_argument('--num_upsampling_layers',
                            choices=('normal', 'more', 'most'), default='normal',
                            help="If 'more', adds upsampling layer between the two middle resnet blocks. If 'most', also add one more upsampling + resnet layer at the end of the generator")
        parser.add_argument('--no_style_spade', action='store_true',
                            help='use ordinary SPADE ResNet blocks instead of StyleSPADE blocks')

        return parser

    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        nf = opt.ngf
        style_dim = opt.z_dim
        self.use_style_spade = not getattr(opt, 'no_style_spade', False)
        self.sw, self.sh = self.compute_latent_vector_size(opt)

        if opt.use_vae:

            self.fc = nn.Linear(opt.z_dim, 16 * nf * self.sw * self.sh)
            self.mapping = nn.Sequential(
                            nn.Linear(opt.z_dim, opt.z_dim),
                            nn.LeakyReLU(0.2),
                            nn.Linear(opt.z_dim, opt.z_dim),
                            nn.LeakyReLU(0.2),
                            nn.Linear(opt.z_dim, opt.z_dim),
                            nn.LeakyReLU(0.2),
                            )
        else:


            self.fc = nn.Conv2d(self.opt.semantic_nc, 16 * nf, 3, padding=1)

        self.head_0 = self.make_spade_block(16 * nf, 16 * nf, opt, style_dim)

        self.G_middle_0 = self.make_spade_block(16 * nf, 16 * nf, opt, style_dim)
        self.G_middle_1 = self.make_spade_block(16 * nf, 16 * nf, opt, style_dim)

        self.up_0 = self.make_spade_block(16 * nf, 8 * nf, opt, style_dim)
        self.up_1 = self.make_spade_block(8 * nf, 4 * nf, opt, style_dim)
        self.up_2 = self.make_spade_block(4 * nf, 2 * nf, opt, style_dim)
        self.up_3 = self.make_spade_block(2 * nf, 1 * nf, opt, style_dim)

        final_nc = nf

        if opt.num_upsampling_layers == 'most':
            self.up_4 = self.make_spade_block(1 * nf, nf // 2, opt, style_dim)
            final_nc = nf // 2

        self.conv_img = nn.Conv2d(final_nc, 3, 3, padding=1)

        self.up = nn.Upsample(scale_factor=2)

    def make_spade_block(self, fin, fout, opt, style_dim):
        if self.use_style_spade:
            return StyleSPADEResnetBlock(fin, fout, opt, style_dim)
        return SPADEResnetBlock(fin, fout, opt)

    def run_spade_block(self, block, x, seg, style):
        if self.use_style_spade:
            return block(x, seg, style)
        return block(x, seg)

    def compute_latent_vector_size(self, opt):
        if opt.num_upsampling_layers == 'normal':
            num_up_layers = 5
        elif opt.num_upsampling_layers == 'more':
            num_up_layers = 6
        elif opt.num_upsampling_layers == 'most':
            num_up_layers = 7
        else:
            raise ValueError('opt.num_upsampling_layers [%s] not recognized' %
                             opt.num_upsampling_layers)

        sw = opt.crop_size // (2**num_up_layers)
        sh = round(sw / opt.aspect_ratio)

        return sw, sh

    def forward(self, input, z=None):
        seg = input

        if self.opt.use_vae:

            if z is None:
                z = torch.randn(input.size(0), self.opt.z_dim,
                                dtype=torch.float32, device=input.device)
            w = self.mapping(z)
            x = self.fc(z)
            x = x.view(-1, 16 * self.opt.ngf, self.sh, self.sw)
        else:

            w = None
            x = F.interpolate(seg, size=(self.sh, self.sw))
            x = self.fc(x)

        x = self.run_spade_block(self.head_0, x, seg, w)

        x = self.up(x)
        x = self.run_spade_block(self.G_middle_0, x, seg, w)

        if self.opt.num_upsampling_layers == 'more' or \
           self.opt.num_upsampling_layers == 'most':
            x = self.up(x)

        x = self.run_spade_block(self.G_middle_1, x, seg, w)

        x = self.up(x)
        x = self.run_spade_block(self.up_0, x, seg, w)
        x = self.up(x)
        x = self.run_spade_block(self.up_1, x, seg, w)
        x = self.up(x)
        x = self.run_spade_block(self.up_2, x, seg, w)
        x = self.up(x)
        x = self.run_spade_block(self.up_3, x, seg, w)

        if self.opt.num_upsampling_layers == 'most':
            x = self.up(x)
            x = self.run_spade_block(self.up_4, x, seg, w)

        x = self.conv_img(F.leaky_relu(x, 2e-1))
        x = F.tanh(x)

        return x


class Pix2PixHDGenerator(BaseNetwork):
    @staticmethod
    def modify_commandline_options(parser, is_train):
        parser.add_argument('--resnet_n_downsample', type=int, default=4, help='number of downsampling layers in netG')
        parser.add_argument('--resnet_n_blocks', type=int, default=9, help='number of residual blocks in the global generator network')
        parser.add_argument('--resnet_kernel_size', type=int, default=3,
                            help='kernel size of the resnet block')
        parser.add_argument('--resnet_initial_kernel_size', type=int, default=7,
                            help='kernel size of the first convolution')
        parser.set_defaults(norm_G='instance')
        return parser

    def __init__(self, opt):
        super().__init__()
        input_nc = opt.semantic_nc

        norm_layer = get_nonspade_norm_layer(opt, opt.norm_G)
        activation = nn.ReLU(False)

        model = []


        model += [nn.ReflectionPad2d(opt.resnet_initial_kernel_size // 2),
                  norm_layer(nn.Conv2d(input_nc, opt.ngf,
                                       kernel_size=opt.resnet_initial_kernel_size,
                                       padding=0)),
                  activation]


        mult = 1
        for i in range(opt.resnet_n_downsample):
            model += [norm_layer(nn.Conv2d(opt.ngf * mult, opt.ngf * mult * 2,
                                           kernel_size=3, stride=2, padding=1)),
                      activation]
            mult *= 2


        for i in range(opt.resnet_n_blocks):
            model += [ResnetBlock(opt.ngf * mult,
                                  norm_layer=norm_layer,
                                  activation=activation,
                                  kernel_size=opt.resnet_kernel_size)]


        for i in range(opt.resnet_n_downsample):
            nc_in = int(opt.ngf * mult)
            nc_out = int((opt.ngf * mult) / 2)
            model += [norm_layer(nn.ConvTranspose2d(nc_in, nc_out,
                                                    kernel_size=3, stride=2,
                                                    padding=1, output_padding=1)),
                      activation]
            mult = mult // 2


        model += [nn.ReflectionPad2d(3),
                  nn.Conv2d(nc_out, opt.output_nc, kernel_size=7, padding=0),
                  nn.Tanh()]

        self.model = nn.Sequential(*model)

    def forward(self, input, z=None):
        return self.model(input)
