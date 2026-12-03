from .train_options import TrainOptions


class ClusterOptions(TrainOptions):
    def initialize(self, parser):
        TrainOptions.initialize(self, parser)
        parser.add_argument('--bg_k', type=int, default=10,
                            help='background cluster count in automatic mode')
        parser.add_argument('--crack_k', type=int, default=10,
                            help='crack cluster count in automatic mode')
        parser.add_argument('--area_blocks', type=int, default=32,
                            help='normalization blocks for feature-region area score')
        parser.add_argument('--bg_area', type=float, default=0.5,
                            help='minimum background feature area score')
        parser.add_argument('--crack_area', type=float, default=0.0,
                            help='minimum crack feature area score')
        parser.add_argument('--other_area', type=float, default=0.0,
                            help='minimum area score for another semantic label')
        parser.add_argument('--cluster_seed', type=int, default=0,
                            help='KMeans random seed')
        parser.add_argument('--cluster_out', type=str, default='',
                            help='output filename; defaults to features_clustered.npy')
        parser.add_argument('--feature_samples_per_label', type=int, default=1,
                            help='number of deterministic spatial feature samples per label/instance when encoding a bank')
        return parser

    def parse(self, save=False):
        opt = super().parse(save=save)
        if opt.crack_k <= 0:
            raise ValueError('--crack_k must be positive.')
        if not opt.mat_data and opt.bg_k <= 0:
            raise ValueError('--bg_k must be positive in automatic mode.')
        if opt.feature_samples_per_label <= 0:
            raise ValueError('--feature_samples_per_label must be positive.')
        return opt
