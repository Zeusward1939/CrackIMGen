from .base_options import BaseOptions


class TestOptions(BaseOptions):
    def initialize(self, parser):
        BaseOptions.initialize(self, parser)
        parser.add_argument('--results_dir', type=str, default='./results', help='saves results here.')
        parser.add_argument('--which_epoch', type=str, default='latest', help='which epoch to load? set to latest to use latest cached model')
        parser.add_argument('--how_many', type=int, default=471, help='how many test images to run')
        parser.add_argument('--repeat_to', type=int, default=0,
                            help='cycle the test loader and save uniquely named outputs until this count; 0 uses one pass')
        parser.add_argument('--clusters', type=str, default='features_clustered.npy',
                            help='cluster file; relative paths use checkpoints/name')
        parser.add_argument('--use_encoded_image', action='store_true',
                            help='if specified, encode the paired real image to get the feature map instead of sampling clusters')
        parser.add_argument('--feat_seed', type=int, default=-1,
                            help='feature sampling seed; negative means random')
        parser.add_argument('--inference_seed', type=int, default=0,
                            help='seed for VAE latent sampling and other inference randomness')
        parser.add_argument('--mat', type=str, default='',
                            help='material name, random, or from_data')
        parser.add_argument('--k', type=str, default='',
                            help='background cluster candidates, e.g. 2 or 0,2,4; empty means random')
        parser.add_argument('--ck', type=str, default='',
                            help='crack cluster candidates, e.g. 1 or 1,3; empty means random')
        parser.add_argument('--save_by_material', action='store_true',
                            help='save generated images under <visual>/<material>/<filename>.png when material metadata is available')
        parser.add_argument('--feature_spatial_mode', choices=('label', 'crack_tiles'),
                            default='label',
                            help='feature-bank sampling mode; label keeps one feature per class, crack_tiles samples crack features per grid tile')
        parser.add_argument('--feature_spatial_tile', type=int, default=32,
                            help='tile size for --feature_spatial_mode crack_tiles')
        parser.add_argument('--compile_mode', choices=('none', 'default', 'reduce-overhead', 'max-autotune'),
                            default='none', help='optional torch.compile mode for netG inference')
        parser.add_argument('--load_inference_encoders', action='store_true',
                            help='also load E/F during inference; unnecessary for random-z plus feature-bank generation')
        parser.add_argument('--no_html_output', action='store_true',
                            help='save images without building the result HTML page')
        parser.add_argument('--save_generated_only', action='store_true',
                            help='do not duplicate input label images in the results directory')
        parser.add_argument('--image_save_workers', type=int, default=0,
                            help='number of background PNG writer threads; 0 writes synchronously')
        parser.add_argument('--benchmark_warmup', type=int, default=10,
                            help='warm-up batches used by benchmark_inference.py')
        parser.add_argument('--benchmark_batches', type=int, default=50,
                            help='timed batches used by benchmark_inference.py')
        parser.set_defaults(preprocess_mode='none')
        parser.set_defaults(serial_batches=True)
        parser.set_defaults(no_flip=True)
        parser.set_defaults(phase='test')
        self.isTrain = False
        return parser
