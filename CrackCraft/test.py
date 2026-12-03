import os
import random
import time
from collections import OrderedDict

import numpy as np
import torch

import data
from models.pix2pix_model import Pix2PixModel
from options.test_options import TestOptions
from util import html
from util.torch_perf import (autocast_context, configure_torch_performance,
                             describe_performance_mode)
from util.visualizer import Visualizer


def main():
    opt = TestOptions().parse()
    random.seed(opt.inference_seed)
    np.random.seed(opt.inference_seed)
    torch.manual_seed(opt.inference_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(opt.inference_seed)
    print('[REPRO] inference seed=%d feature seed=%d' %
          (opt.inference_seed, opt.feat_seed))
    configure_torch_performance(torch, opt)
    print('[PERF] %s compile=%s' % (
        describe_performance_mode(torch, opt), opt.compile_mode))
    test_start_time = time.time()
    print('[TEST START] name=%s phase=%s epoch=%s time=%s' %
          (opt.name, opt.phase, opt.which_epoch,
           time.strftime('%Y-%m-%d %H:%M:%S',
                         time.localtime(test_start_time))))

    dataloader = data.create_dataloader(opt)
    model = Pix2PixModel(opt)
    model.eval()
    visualizer = Visualizer(opt)

    web_dir = os.path.join(opt.results_dir, opt.name,
                           '%s_%s' % (opt.phase, opt.which_epoch))
    if opt.no_html_output:
        webpage = html.ImageDirectory(web_dir)
    else:
        webpage = html.HTML(
            web_dir,
            'Experiment = %s, Phase = %s, Epoch = %s' %
            (opt.name, opt.phase, opt.which_epoch))

    processed_count = 0
    repeat_counts = {}
    target_count = opt.repeat_to if opt.repeat_to > 0 else opt.how_many
    with torch.inference_mode():
        while processed_count < target_count:
            pass_count = 0
            for i, data_i in enumerate(dataloader):
                if processed_count >= target_count:
                    break
                with autocast_context(torch, opt):
                    generated = model(data_i, mode='inference')


                generated_cpu = generated.detach().float().cpu()
                label_cpu = None
                if not opt.save_generated_only:
                    label_cpu = data_i['label'].detach().cpu()
                img_path = list(data_i.get('output_path', data_i['path']))

                for b in range(generated_cpu.shape[0]):
                    if processed_count >= target_count:
                        break
                    source_path = str(img_path[b])
                    save_path = source_path
                    if opt.repeat_to > 0:
                        repeat_index = repeat_counts.get(source_path, 0)
                        repeat_counts[source_path] = repeat_index + 1
                        stem, extension = os.path.splitext(source_path)
                        save_path = '%s_repeat%04d%s' % (
                            stem, repeat_index, extension or '.png')
                    print('process image... %s' % save_path)
                    visuals = OrderedDict()
                    if label_cpu is not None:
                        visuals['input_label'] = label_cpu[b]
                    visuals['synthesized_image'] = generated_cpu[b]
                    visualizer.save_images(webpage, visuals, [save_path])
                    processed_count += 1
                    pass_count += 1
            if opt.repeat_to <= 0:
                break
            if pass_count == 0:
                raise RuntimeError('Cannot repeat an empty test dataset.')

    visualizer.close()
    webpage.save()
    test_elapsed = time.time() - test_start_time
    print('[TEST END] name=%s phase=%s epoch=%s images=%d elapsed_sec=%.2f end_time=%s' %
          (opt.name, opt.phase, opt.which_epoch, processed_count,
           test_elapsed,
           time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())))


if __name__ == '__main__':
    main()
