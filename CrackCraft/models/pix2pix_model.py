import os
import numpy as np
import torch
import torch.nn.functional as F
import models.networks as networks
import util.util as util
from util.feature_bank import is_grouped_bank, select_centers


class Pix2PixModel(torch.nn.Module):
    @staticmethod
    def modify_commandline_options(parser, is_train):
        networks.modify_commandline_options(parser, is_train)
        return parser

    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.use_features = opt.instance_feat or opt.label_feat
        self.features_clustered = None
        self.feature_rng = None
        self.current_materials = None

        self.netG, self.netD, self.netE, self.netF = self.initialize_networks(opt)
        self.configure_memory_format()
        self.compile_inference_generator()


        if opt.isTrain:
            self.criterionGAN = networks.GANLoss(
                opt.gan_mode, opt=self.opt)
            self.criterionFeat = torch.nn.L1Loss()
            if not opt.no_vgg_loss:
                self.criterionVGG = networks.VGGLoss(self.opt.gpu_ids)
                if self.use_gpu() and getattr(opt, 'channels_last', False):
                    self.criterionVGG.to(memory_format=torch.channels_last)
            if opt.use_vae:
                self.KLDLoss = networks.KLDLoss()


    def forward(self, data, mode):
        self.current_materials = data.get('material')
        input_semantics, real_image, feature_target = self.preprocess_input(data)

        if mode == 'generator':
            g_loss, generated = self.compute_generator_loss(
                input_semantics, real_image, feature_target)
            return g_loss, generated
        elif mode == 'discriminator':
            d_loss = self.compute_discriminator_loss(
                input_semantics, real_image, feature_target)
            return d_loss
        elif mode == 'encode_only':
            z, mu, logvar = self.encode_z(real_image)
            return mu, logvar
        elif mode == 'encode_features':
            return self.encode_features(real_image, feature_target)
        elif mode == 'inference':
            with torch.no_grad():
                fake_image, _ = self.generate_fake(
                    input_semantics, real_image, feature_target,
                    use_random_z=True)
            return fake_image
        else:
            raise ValueError("|mode| is invalid")

    def create_optimizers(self, opt):
        G_params = list(self.netG.parameters())
        if opt.use_vae and self.netE is not None:
            G_params += list(self.netE.parameters())
        if self.use_features and self.netF is not None:
            G_params += list(self.netF.parameters())
        if opt.isTrain:
            D_params = list(self.netD.parameters())

        beta1, beta2 = opt.beta1, opt.beta2
        if opt.no_TTUR:
            G_lr, D_lr = opt.lr, opt.lr
        else:
            G_lr, D_lr = opt.lr / 2, opt.lr * 2

        optimizer_G = torch.optim.Adam(G_params, lr=G_lr, betas=(beta1, beta2))
        optimizer_D = torch.optim.Adam(D_params, lr=D_lr, betas=(beta1, beta2))

        return optimizer_G, optimizer_D

    def save(self, epoch):
        util.save_network(self.netG, 'G', epoch, self.opt)
        util.save_network(self.netD, 'D', epoch, self.opt)
        if self.opt.use_vae and self.netE is not None:
            util.save_network(self.netE, 'E', epoch, self.opt)
        if self.use_features and self.netF is not None:
            util.save_network(self.netF, 'F', epoch, self.opt)


    def initialize_networks(self, opt):
        feature_encoding_only = bool(
            getattr(opt, 'feature_encoding_only', False))
        inference_without_encoders = not opt.isTrain and \
            hasattr(opt, 'load_inference_encoders') and \
            not opt.load_inference_encoders
        need_E = opt.use_vae and not inference_without_encoders and \
            not feature_encoding_only
        need_F = self.use_features and (
            not inference_without_encoders or
            getattr(opt, 'use_encoded_image', False))
        netG = networks.define_G(opt) if not feature_encoding_only else None
        netD = networks.define_D(opt) if opt.isTrain and \
            not feature_encoding_only else None
        netE = networks.define_E(opt) if need_E else None
        netF = networks.define_F(opt) if need_F else None

        if not opt.isTrain or opt.continue_train:
            if netG is not None:
                netG = util.load_network(netG, 'G', opt.which_epoch, opt)
            if opt.isTrain:
                netD = util.load_network(netD, 'D', opt.which_epoch, opt)
            if netE is not None:
                netE = util.load_network(netE, 'E', opt.which_epoch, opt)
            if netF is not None:
                netF = util.load_network(netF, 'F', opt.which_epoch, opt)

        return netG, netD, netE, netF

    def configure_memory_format(self):
        if not (self.use_gpu() and getattr(self.opt, 'channels_last', False)):
            return
        for network in (self.netG, self.netD, self.netE, self.netF):
            if network is not None:
                network.to(memory_format=torch.channels_last)

    def compile_inference_generator(self):
        mode = str(getattr(self.opt, 'compile_mode', 'none'))
        if self.opt.isTrain or mode == 'none' or self.netG is None:
            return
        if not hasattr(torch, 'compile'):
            raise RuntimeError('--compile_mode requires PyTorch 2.0 or newer.')
        print('Compiling netG for inference (mode=%s)...' % mode)
        self.netG = torch.compile(self.netG, mode=mode, dynamic=False)


    def preprocess_input(self, data):

        data['label'] = data['label'].long()
        if self.use_gpu():
            non_blocking = bool(getattr(self.opt, 'pin_memory', True))
            data['label'] = data['label'].cuda(non_blocking=non_blocking)
            data['instance'] = data['instance'].cuda(non_blocking=non_blocking)
            data['image'] = data['image'].cuda(non_blocking=non_blocking)


        label_map = data['label']
        bs, _, h, w = label_map.size()
        nc = self.opt.label_nc + 1 if self.opt.contain_dontcare_label \
            else self.opt.label_nc
        input_label = torch.zeros(
            bs, nc, h, w, dtype=torch.float32, device=label_map.device)
        input_semantics = input_label.scatter_(1, label_map, 1.0)


        if not self.opt.no_instance:
            inst_map = data['instance']
            instance_edge_map = self.get_edges(inst_map)
            input_semantics = torch.cat((input_semantics, instance_edge_map), dim=1)

        if self.opt.instance_feat:
            if self.opt.no_instance:
                raise ValueError('--instance_feat requires instance maps. Set --no_instance False and provide *_inst data.')
            feature_target = data['instance'].long()
        elif self.opt.label_feat:
            feature_target = label_map
        else:
            feature_target = None

        if getattr(self.opt, 'channels_last', False):
            input_semantics = input_semantics.contiguous(
                memory_format=torch.channels_last)
            data['image'] = data['image'].contiguous(
                memory_format=torch.channels_last)

        return input_semantics, data['image'], feature_target

    def compute_generator_loss(self, input_semantics, real_image, feature_target):
        G_losses = {}

        fake_image, KLD_loss = self.generate_fake(
            input_semantics, real_image, feature_target,
            compute_kld_loss=self.opt.use_vae)

        if self.opt.use_vae:
            G_losses['KLD'] = KLD_loss

        pred_fake, pred_real = self.discriminate(
            input_semantics, fake_image, real_image)

        G_losses['GAN'] = self.criterionGAN(pred_fake, True,
                                            for_discriminator=False)

        if not self.opt.no_ganFeat_loss:
            num_D = len(pred_fake)
            GAN_Feat_loss = input_semantics.new_zeros(1)
            for i in range(num_D):

                num_intermediate_outputs = len(pred_fake[i]) - 1
                for j in range(num_intermediate_outputs):
                    unweighted_loss = self.criterionFeat(
                        pred_fake[i][j], pred_real[i][j].detach())
                    GAN_Feat_loss += unweighted_loss * self.opt.lambda_feat / num_D
            G_losses['GAN_Feat'] = GAN_Feat_loss

        if not self.opt.no_vgg_loss:
            G_losses['VGG'] = self.criterionVGG(fake_image, real_image) \
                * self.opt.lambda_vgg

        if getattr(self.opt, 'lambda_crack_l1', 0.0) > 0:
            crack_mask = self.get_crack_focus_mask(input_semantics)
            crack_l1 = torch.abs(fake_image - real_image) * crack_mask
            normalizer = crack_mask.mean().clamp(min=1e-6)
            G_losses['Crack_L1'] = crack_l1.mean() / normalizer * self.opt.lambda_crack_l1

        return G_losses, fake_image

    def compute_discriminator_loss(self, input_semantics, real_image, feature_target):
        D_losses = {}
        with torch.no_grad():
            fake_image, _ = self.generate_fake(
                input_semantics, real_image, feature_target)
            fake_image = fake_image.detach()
            fake_image.requires_grad_()

        pred_fake, pred_real = self.discriminate(
            input_semantics, fake_image, real_image)

        D_losses['D_Fake'] = self.criterionGAN(pred_fake, False,
                                               for_discriminator=True)
        D_losses['D_real'] = self.criterionGAN(pred_real, True,
                                               for_discriminator=True)

        return D_losses

    def encode_z(self, real_image):
        mu, logvar = self.netE(real_image)
        z = self.reparameterize(mu, logvar)
        return z, mu, logvar

    def generate_fake(self, input_semantics, real_image, feature_target,
                      compute_kld_loss=False, use_random_z=False):
        z = None
        KLD_loss = None
        if self.opt.use_vae:
            if use_random_z:
                pass
            else:
                z, mu, logvar = self.encode_z(real_image)
                if compute_kld_loss:
                    KLD_loss = self.KLDLoss(mu, logvar) * self.opt.lambda_kld
        generator_semantics = self.add_encoded_features(
            input_semantics, real_image, feature_target, use_random_z)
        fake_image = self.netG(generator_semantics, z=z)

        assert (not compute_kld_loss) or self.opt.use_vae, \
            "You cannot compute KLD loss if opt.use_vae == False"

        return fake_image, KLD_loss

    def add_encoded_features(self, input_semantics, real_image, feature_target,
                             use_random_z=False):
        if not self.use_features:
            return input_semantics
        if feature_target is None:
            raise ValueError('Feature conditioning is enabled but no label/instance target map was provided.')

        use_encoded_image = getattr(self.opt, 'use_encoded_image', False)
        if self.opt.isTrain or use_encoded_image:
            feat_map = self.netF(real_image, feature_target)
        else:
            feat_map = self.sample_features(feature_target)

        if feat_map.size()[2:] != input_semantics.size()[2:]:
            feat_map = torch.nn.functional.interpolate(
                feat_map, size=input_semantics.size()[2:], mode='nearest')

        return torch.cat((input_semantics, feat_map), dim=1)

    def get_cluster_path(self):
        cluster_path = getattr(self.opt, 'clusters', 'features_clustered.npy')
        if os.path.isabs(cluster_path):
            return cluster_path
        return os.path.join(self.opt.checkpoints_dir, self.opt.name, cluster_path)

    def load_feature_clusters(self):
        if self.features_clustered is None:
            cluster_path = self.get_cluster_path()
            self.features_clustered = np.load(
                cluster_path, encoding='latin1', allow_pickle=True).item()
        return self.features_clustered

    def sample_features(self, target_map):
        if getattr(self.opt, 'label_feat', False) and \
                not getattr(self.opt, 'instance_feat', False):
            return self.sample_label_features(target_map)

        features_clustered = self.load_feature_clusters()
        rng = self.get_feature_rng()
        if target_map.dim() == 3:
            target_map = target_map.unsqueeze(1)
        if target_map.dim() == 4 and target_map.size(1) != 1:
            target_map = target_map[:, :1]

        bs, _, h, w = target_map.size()
        feat_map = target_map.new_zeros(
            (bs, self.opt.feat_num, h, w), dtype=torch.float32)
        if self.use_gpu():
            feat_map = feat_map.cuda()

        target_np = target_map.detach().cpu().numpy().astype(int)
        for b in range(bs):
            shared_material = self.resolve_sample_material(features_clustered, b, rng)
            for instance_id in np.unique(target_np[b]):
                label = int(instance_id if instance_id < 1000 else instance_id // 1000)
                centers, _ = select_centers(
                    features_clustered, label, shared_material, rng)
                if centers is None:
                    continue
                if centers.shape[0] == 0:
                    continue
                background = label == getattr(self.opt, 'background_label_idx', 0)
                crack = label == getattr(self.opt, 'crack_label_idx', 1)
                candidates = self.parse_cluster_candidates(
                    getattr(self.opt, 'k' if background else 'ck' if crack else '', '')) \
                    if (background or crack) else []
                if candidates:
                    invalid = [idx for idx in candidates if idx >= centers.shape[0]]
                    if invalid:
                        option = '--k' if background else '--ck'
                        if is_grouped_bank(features_clustered):
                            group = '%s material %s' % (
                                'background' if background else 'crack', shared_material)
                        else:
                            group = 'automatic background' if background else 'automatic crack'
                        raise ValueError(
                            '%s contains out-of-range value(s) %s for %s; valid values are 0..%d.' %
                            (option, ','.join(str(idx) for idx in invalid),
                             group, centers.shape[0] - 1))
                    cluster_idx = int(rng.choice(candidates))
                else:
                    cluster_idx = rng.randint(0, centers.shape[0])
                feat = torch.as_tensor(
                    centers[cluster_idx, :self.opt.feat_num],
                    dtype=feat_map.dtype,
                    device=feat_map.device)
                mask = target_map[b, 0] == int(instance_id)
                feat_map[b, :, mask] = feat.view(self.opt.feat_num, 1)

        return feat_map

    def sample_label_features(self, target_map):

        if getattr(self.opt, 'feature_spatial_mode', 'label') != 'label':
            return self.sample_spatial_label_features(target_map)

        features_clustered = self.load_feature_clusters()
        rng = self.get_feature_rng()
        if target_map.dim() == 3:
            target_map = target_map.unsqueeze(1)
        if target_map.dim() == 4 and target_map.size(1) != 1:
            target_map = target_map[:, :1]

        bs, _, h, w = target_map.size()
        selected = np.zeros(
            (bs, self.opt.label_nc, self.opt.feat_num), dtype=np.float32)
        for b in range(bs):
            material = self.resolve_sample_material(features_clustered, b, rng)
            for label in range(self.opt.label_nc):
                centers, _ = select_centers(
                    features_clustered, label, material, rng)
                if centers is None or centers.shape[0] == 0:
                    continue
                cluster_idx = self.select_cluster_index(
                    features_clustered, centers, label, material, rng)
                selected[b, label] = centers[
                    cluster_idx, :self.opt.feat_num]

        selected_tensor = torch.as_tensor(
            selected, dtype=torch.float32, device=target_map.device)
        label_ids = target_map[:, 0].long()
        flat_ids = label_ids.reshape(bs, -1, 1).expand(
            -1, -1, self.opt.feat_num)
        flat_features = selected_tensor.gather(1, flat_ids)
        feat_map = flat_features.reshape(
            bs, h, w, self.opt.feat_num).permute(0, 3, 1, 2)
        if getattr(self.opt, 'channels_last', False):
            feat_map = feat_map.contiguous(memory_format=torch.channels_last)
        return feat_map

    def sample_spatial_label_features(self, target_map):

        mode = getattr(self.opt, 'feature_spatial_mode', 'label')
        if mode != 'crack_tiles':
            raise ValueError('Unsupported feature_spatial_mode: %s' % mode)

        features_clustered = self.load_feature_clusters()
        rng = self.get_feature_rng()
        if target_map.dim() == 3:
            target_map = target_map.unsqueeze(1)
        if target_map.dim() == 4 and target_map.size(1) != 1:
            target_map = target_map[:, :1]

        bs, _, h, w = target_map.size()
        feat_map = target_map.new_zeros(
            (bs, self.opt.feat_num, h, w), dtype=torch.float32)
        crack_label = getattr(self.opt, 'crack_label_idx', 1)
        tile = max(1, int(getattr(self.opt, 'feature_spatial_tile', 32)))

        for b in range(bs):
            material = self.resolve_sample_material(features_clustered, b, rng)
            label_ids = target_map[b, 0].long()
            for label in range(self.opt.label_nc):
                centers, _ = select_centers(
                    features_clustered, label, material, rng)
                if centers is None or centers.shape[0] == 0:
                    continue

                label_mask = label_ids == label
                if not bool(label_mask.any()):
                    continue

                if label != crack_label:
                    cluster_idx = self.select_cluster_index(
                        features_clustered, centers, label, material, rng)
                    feat = torch.as_tensor(
                        centers[cluster_idx, :self.opt.feat_num],
                        dtype=feat_map.dtype,
                        device=feat_map.device)
                    feat_map[b, :, label_mask] = feat.view(self.opt.feat_num, 1)
                    continue

                for y0 in range(0, h, tile):
                    y1 = min(h, y0 + tile)
                    for x0 in range(0, w, tile):
                        x1 = min(w, x0 + tile)
                        tile_mask = label_mask[y0:y1, x0:x1]
                        if not bool(tile_mask.any()):
                            continue
                        cluster_idx = self.select_cluster_index(
                            features_clustered, centers, label, material, rng)
                        feat = torch.as_tensor(
                            centers[cluster_idx, :self.opt.feat_num],
                            dtype=feat_map.dtype,
                            device=feat_map.device)
                        feat_map[b, :, y0:y1, x0:x1][:, tile_mask] = feat.view(
                            self.opt.feat_num, 1)

        if getattr(self.opt, 'channels_last', False):
            feat_map = feat_map.contiguous(memory_format=torch.channels_last)
        return feat_map

    def select_cluster_index(self, feature_bank, centers, label, material, rng):
        background = label == getattr(self.opt, 'background_label_idx', 0)
        crack = label == getattr(self.opt, 'crack_label_idx', 1)
        option_name = 'k' if background else 'ck' if crack else ''
        candidates = self.parse_cluster_candidates(
            getattr(self.opt, option_name, '')) if option_name else []
        if not candidates:
            return int(rng.randint(0, centers.shape[0]))

        invalid = [idx for idx in candidates if idx >= centers.shape[0]]
        if invalid:
            option = '--k' if background else '--ck'
            if is_grouped_bank(feature_bank):
                group = '%s material %s' % (
                    'background' if background else 'crack', material)
            else:
                group = 'automatic background' if background else 'automatic crack'
            raise ValueError(
                '%s contains out-of-range value(s) %s for %s; valid values are 0..%d.' %
                (option, ','.join(str(idx) for idx in invalid),
                 group, centers.shape[0] - 1))
        return int(rng.choice(candidates))

    def resolve_sample_material(self, feature_bank, batch_index, rng):
        if not is_grouped_bank(feature_bank):
            return None
        requested = str(getattr(self.opt, 'mat', '') or '').strip()
        if requested == 'from_data':
            requested = self.get_data_material(batch_index)
        if requested and requested != 'random':
            return requested

        background_label = getattr(self.opt, 'background_label_idx', 0)
        _, selected = select_centers(
            feature_bank, background_label, None, rng)
        return selected

    def get_data_material(self, batch_index):
        if self.current_materials is None:
            raise ValueError('--mat from_data requires --mat_data.')
        if isinstance(self.current_materials, (list, tuple)):
            return str(self.current_materials[batch_index])
        return str(self.current_materials)

    @staticmethod
    def parse_cluster_candidates(value):
        if value is None:
            return []
        if isinstance(value, (list, tuple)):
            raw_items = value
        else:
            raw_items = str(value).replace(',', ' ').split()
        values = [int(item) for item in raw_items if str(item).strip()]
        if values == [-1]:
            return []
        if any(value < 0 for value in values):
            raise ValueError('Cluster candidates must be non-negative, or use -1 alone for random.')

        return list(dict.fromkeys(values))

    def encode_features(self, real_image, feature_target):
        if not self.use_features:
            raise ValueError('Enable --label_feat or --instance_feat before encoding features.')
        if feature_target is None:
            raise ValueError('Feature target map is missing.')

        feat_map = self.netF(real_image, feature_target)
        if feature_target.dim() == 3:
            feature_target = feature_target.unsqueeze(1)
        if feature_target.dim() == 4 and feature_target.size(1) != 1:
            feature_target = feature_target[:, :1]

        feat_num = self.opt.feat_num
        h, w = feature_target.size()[2], feature_target.size()[3]
        block_num = max(1, getattr(self.opt, 'area_blocks', 32))
        features = {}
        for label in range(self.opt.label_nc):
            features[label] = np.zeros((0, feat_num + 1))

        target_np = feature_target.detach().cpu().numpy().astype(int)
        for b in range(real_image.size(0)):
            for instance_id in np.unique(target_np[b]):
                label = int(instance_id if instance_id < 1000 else instance_id // 1000)
                if label not in features:
                    continue
                idx = (feature_target[b, 0] == int(instance_id)).nonzero()
                num = idx.size(0)
                if num == 0:
                    continue
                samples_per_label = max(
                    1, int(getattr(self.opt, 'feature_samples_per_label', 1)))
                if samples_per_label == 1 or num == 1:
                    sample_positions = [num // 2]
                else:
                    sample_count = min(samples_per_label, num)
                    sample_positions = np.linspace(
                        0, num - 1, sample_count, dtype=np.int64).tolist()

                values = np.zeros((len(sample_positions), feat_num + 1))
                for row, pos in enumerate(sample_positions):
                    y, x = idx[int(pos)]
                    for k in range(feat_num):
                        values[row, k] = feat_map[b, k, y, x].item()
                    values[row, feat_num] = float(num) / max(1, (h * w // block_num))
                features[label] = np.append(features[label], values, axis=0)

        return features

    def get_feature_rng(self):
        seed = getattr(self.opt, 'feat_seed', -1)
        if seed is not None and seed >= 0:
            if self.feature_rng is None:
                self.feature_rng = np.random.RandomState(seed)
            return self.feature_rng
        return np.random

    def get_crack_focus_mask(self, input_semantics):
        crack_idx = getattr(self.opt, 'crack_label_idx', 1)
        if crack_idx < 0 or crack_idx >= input_semantics.size(1):
            return input_semantics.new_zeros(
                input_semantics.size(0), 1,
                input_semantics.size(2), input_semantics.size(3))

        mask = input_semantics[:, crack_idx:crack_idx + 1].float()
        dilation = max(0, getattr(self.opt, 'crack_l1_dilate', 0))
        if dilation > 0:
            kernel_size = dilation * 2 + 1
            mask = F.max_pool2d(mask, kernel_size=kernel_size,
                                stride=1, padding=dilation)
        return (mask > 0.5).float()

    def apply_diffaugment(self, tensor, semantic_nc):
        policy = getattr(self.opt, 'diffaug_policy', 'none')
        if policy is None:
            return tensor
        policies = [p.strip().lower() for p in policy.split(',') if p.strip()]
        if not policies or 'none' in policies:
            return tensor

        augmented = tensor
        if 'color' in policies:
            augmented = self.diffaugment_color(augmented, semantic_nc)
        if 'translation' in policies:
            augmented = self.diffaugment_translation(augmented)
        if 'cutout' in policies:
            augmented = self.diffaugment_cutout(augmented)
        return augmented

    def diffaugment_color(self, tensor, semantic_nc):
        if semantic_nc >= tensor.size(1):
            return tensor

        semantics = tensor[:, :semantic_nc]
        image = tensor[:, semantic_nc:]
        if image.size(1) == 0:
            return tensor

        batch_size = image.size(0)
        device = image.device
        brightness = (torch.rand(batch_size, 1, 1, 1, device=device) - 0.5) * 0.2
        image = image + brightness

        contrast = torch.rand(batch_size, 1, 1, 1, device=device) * 0.4 + 0.8
        image_mean = image.mean(dim=(2, 3), keepdim=True)
        image = (image - image_mean) * contrast + image_mean

        if image.size(1) >= 3:
            saturation = torch.rand(batch_size, 1, 1, 1, device=device) * 0.4 + 0.8
            gray = image.mean(dim=1, keepdim=True)
            image = (image - gray) * saturation + gray

        return torch.cat([semantics, image], dim=1)

    def diffaugment_translation(self, tensor):
        ratio = getattr(self.opt, 'diffaug_translation_ratio', 0.125)
        if ratio <= 0:
            return tensor

        batch_size, _, height, width = tensor.size()
        max_shift_x = int(round(width * ratio))
        max_shift_y = int(round(height * ratio))
        if max_shift_x < 1 and max_shift_y < 1:
            return tensor

        padded = F.pad(tensor,
                       [max_shift_x, max_shift_x, max_shift_y, max_shift_y],
                       mode='constant', value=0)
        if max_shift_x > 0:
            shift_x = torch.randint(
                -max_shift_x, max_shift_x + 1,
                (batch_size,), device=tensor.device)
        else:
            shift_x = torch.zeros(batch_size, dtype=torch.long,
                                  device=tensor.device)
        if max_shift_y > 0:
            shift_y = torch.randint(
                -max_shift_y, max_shift_y + 1,
                (batch_size,), device=tensor.device)
        else:
            shift_y = torch.zeros(batch_size, dtype=torch.long,
                                  device=tensor.device)

        y_index = torch.arange(height, device=tensor.device)[None, :] + \
            max_shift_y + shift_y[:, None]
        x_index = torch.arange(width, device=tensor.device)[None, :] + \
            max_shift_x + shift_x[:, None]
        row_index = y_index[:, None, :, None].expand(
            batch_size, tensor.size(1), height, padded.size(3))
        rows = padded.gather(2, row_index)
        col_index = x_index[:, None, None, :].expand(
            batch_size, tensor.size(1), height, width)
        return rows.gather(3, col_index)

    def diffaugment_cutout(self, tensor):
        ratio = getattr(self.opt, 'diffaug_cutout_ratio', 0.25)
        if ratio <= 0:
            return tensor

        batch_size, _, height, width = tensor.size()
        cutout_h = int(round(height * ratio))
        cutout_w = int(round(width * ratio))
        if cutout_h < 1 or cutout_w < 1:
            return tensor

        center_y = torch.randint(
            0, height, (batch_size,), device=tensor.device)
        center_x = torch.randint(
            0, width, (batch_size,), device=tensor.device)
        y0 = (center_y - cutout_h // 2).clamp(min=0)
        x0 = (center_x - cutout_w // 2).clamp(min=0)
        y1 = (y0 + cutout_h).clamp(max=height)
        x1 = (x0 + cutout_w).clamp(max=width)
        yy = torch.arange(height, device=tensor.device)[None, :, None]
        xx = torch.arange(width, device=tensor.device)[None, None, :]
        cutout = (yy >= y0[:, None, None]) & (yy < y1[:, None, None]) & \
            (xx >= x0[:, None, None]) & (xx < x1[:, None, None])
        return tensor.masked_fill(cutout[:, None], 0)


    def discriminate(self, input_semantics, fake_image, real_image):
        fake_concat = torch.cat([input_semantics, fake_image], dim=1)
        real_concat = torch.cat([input_semantics, real_image], dim=1)


        fake_and_real = torch.cat([fake_concat, real_concat], dim=0)
        if self.opt.isTrain:
            fake_and_real = self.apply_diffaugment(
                fake_and_real, semantic_nc=input_semantics.size(1))

        discriminator_out = self.netD(fake_and_real)

        pred_fake, pred_real = self.divide_pred(discriminator_out)

        return pred_fake, pred_real


    def divide_pred(self, pred):


        if type(pred) == list:
            fake = []
            real = []
            for p in pred:
                fake.append([tensor[:tensor.size(0) // 2] for tensor in p])
                real.append([tensor[tensor.size(0) // 2:] for tensor in p])
        else:
            fake = pred[:pred.size(0) // 2]
            real = pred[pred.size(0) // 2:]

        return fake, real

    def get_edges(self, t):
        edge = torch.zeros_like(t, dtype=torch.bool)
        edge[:, :, :, 1:] = edge[:, :, :, 1:] | (t[:, :, :, 1:] != t[:, :, :, :-1])
        edge[:, :, :, :-1] = edge[:, :, :, :-1] | (t[:, :, :, 1:] != t[:, :, :, :-1])
        edge[:, :, 1:, :] = edge[:, :, 1:, :] | (t[:, :, 1:, :] != t[:, :, :-1, :])
        edge[:, :, :-1, :] = edge[:, :, :-1, :] | (t[:, :, 1:, :] != t[:, :, :-1, :])
        return edge.float()

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return eps.mul(std) + mu

    def use_gpu(self):
        return len(self.opt.gpu_ids) > 0
