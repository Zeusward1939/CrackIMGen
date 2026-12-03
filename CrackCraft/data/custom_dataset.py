from data.pix2pix_dataset import Pix2pixDataset
from data.image_folder import make_dataset
import os
from options.material_config import load_material_config


class CustomDataset(Pix2pixDataset):


    @staticmethod
    def modify_commandline_options(parser, is_train):
        parser = Pix2pixDataset.modify_commandline_options(parser, is_train)
        parser.set_defaults(preprocess_mode='none')
        load_size = 384 if is_train else 384
        parser.set_defaults(load_size=load_size)
        parser.set_defaults(crop_size=384)
        parser.set_defaults(display_winsize=384)
        parser.set_defaults(label_nc=2)
        parser.set_defaults(contain_dontcare_label=False)

        parser.add_argument('--instance_dir', type=str, default='',
                            help='path to the directory that contains instance maps. Leave black if not exists')
        parser.add_argument('--mat_balance', action='store_true',
                            help='sample material folders with equal probability during training')
        return parser

    def get_paths(self, opt):
        if opt.mat_data:
            return self.get_material_paths(opt)

        root = opt.dataroot
        phase = 'test' if opt.phase == 'test' else opt.phase

        label_dir = os.path.join(root, '%s_label' % phase)
        label_paths = make_dataset(label_dir, recursive=False, read_cache=True)

        image_dir = os.path.join(root, '%s_img' % phase)
        need_images = opt.isTrain or getattr(opt, 'use_encoded_image', False)
        if need_images or os.path.isdir(image_dir):
            image_paths = make_dataset(image_dir, recursive=False, read_cache=True)
        else:
            image_paths = []

        if need_images or image_paths:
            assert len(label_paths) == len(image_paths), "The #images in %s and %s do not match."


        if not opt.no_instance:
            instance_dir = os.path.join(root, '%s_inst' % phase)
            instance_paths = make_dataset(instance_dir, recursive=False, read_cache=True)
        else:
            instance_paths = []

        return label_paths, image_paths, instance_paths

    @staticmethod
    def _selected_materials(root, config_path):
        selected = list(load_material_config(config_path))
        available = sorted(name for name in os.listdir(root)
                           if not name.startswith('.') and os.path.isdir(os.path.join(root, name)))
        missing = sorted(set(selected) - set(available))
        if missing:
            raise ValueError('Unknown material folder(s) under %s: %s' %
                             (root, ', '.join(missing)))
        return selected

    @staticmethod
    def _paths_by_stem(directory):
        paths = make_dataset(directory, recursive=False, read_cache=True)
        result = {}
        for path in paths:
            stem = os.path.splitext(os.path.basename(path))[0]
            if stem in result:
                raise ValueError('Duplicate sample stem %r in %s' % (stem, directory))
            result[stem] = path
        return result

    def get_material_paths(self, opt):
        root = opt.dataroot
        if not os.path.isdir(root):
            raise ValueError('Dataset root is not a directory: %s' % root)
        phase = 'test' if opt.phase == 'test' else opt.phase
        materials = self._selected_materials(root, opt.mat_cfg)
        if not materials:
            raise ValueError('No material folders found under %s' % root)

        label_paths, image_paths, instance_paths, material_names = [], [], [], []
        need_images = opt.isTrain or getattr(opt, 'use_encoded_image', False)

        for material in materials:
            material_root = os.path.join(root, material)
            label_dir = os.path.join(material_root, '%s_label' % phase)
            image_dir = os.path.join(material_root, '%s_img' % phase)
            if not os.path.isdir(label_dir):
                raise ValueError('Missing %s label directory: %s' % (material, label_dir))

            labels = self._paths_by_stem(label_dir)
            if not labels:
                raise ValueError('No label images found for material %s in %s' %
                                 (material, label_dir))
            has_images = os.path.isdir(image_dir)
            if need_images and not has_images:
                raise ValueError('Missing %s image directory: %s' % (material, image_dir))
            images = self._paths_by_stem(image_dir) if has_images else {}

            if need_images or has_images:
                missing_images = sorted(set(labels) - set(images))
                extra_images = sorted(set(images) - set(labels))
                if missing_images or extra_images:
                    raise ValueError(
                        'Unpaired files for material %s: %d labels without images, '
                        '%d images without labels.' %
                        (material, len(missing_images), len(extra_images)))

            instances = {}
            if not opt.no_instance:
                instance_dir = os.path.join(material_root, '%s_inst' % phase)
                if not os.path.isdir(instance_dir):
                    raise ValueError('Missing %s instance directory: %s' %
                                     (material, instance_dir))
                instances = self._paths_by_stem(instance_dir)
                if set(instances) != set(labels):
                    raise ValueError('Instance maps do not match labels for material %s.' % material)

            stems = list(labels)
            from util import util
            util.natural_sort(stems)
            for stem in stems:
                label_paths.append(labels[stem])
                if images:
                    image_paths.append(images[stem])
                if instances:
                    instance_paths.append(instances[stem])
                material_names.append(material)

        print('materials: %s' % ', '.join(
            '%s=%d' % (name, material_names.count(name)) for name in materials))
        return label_paths, image_paths, instance_paths, material_names
