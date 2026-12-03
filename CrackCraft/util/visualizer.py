import os
import ntpath
import time
from concurrent.futures import ThreadPoolExecutor
from . import util
from . import html
import scipy.misc
try:
    from StringIO import StringIO
except ImportError:
    from io import BytesIO

class Visualizer():
    def __init__(self, opt):
        self.opt = opt
        self.tf_log = opt.isTrain and opt.tf_log
        self.use_html = opt.isTrain and not opt.no_html
        self.win_size = opt.display_winsize
        self.name = opt.name
        save_workers = max(0, int(getattr(opt, 'image_save_workers', 0)))
        self.image_executor = ThreadPoolExecutor(
            max_workers=save_workers) if save_workers > 0 else None
        self.image_futures = []
        if self.tf_log:
            import tensorflow as tf
            self.tf = tf
            self.log_dir = os.path.join(opt.checkpoints_dir, opt.name, 'logs')
            self.writer = tf.summary.FileWriter(self.log_dir)

        if self.use_html:
            self.web_dir = os.path.join(opt.checkpoints_dir, opt.name, 'web')
            self.img_dir = os.path.join(self.web_dir, 'images')
            print('create web directory %s...' % self.web_dir)
            util.mkdirs([self.web_dir, self.img_dir])
        if opt.isTrain:
            self.log_name = os.path.join(opt.checkpoints_dir, opt.name, 'loss_log.txt')
            with open(self.log_name, "a") as log_file:
                now = time.strftime("%c")
                log_file.write('================ Training Loss (%s) ================\n' % now)


    def display_current_results(self, visuals, epoch, step):


        visuals = self.convert_visuals_to_numpy(visuals)

        if self.tf_log:
            img_summaries = []
            for label, image_numpy in visuals.items():

                try:
                    s = StringIO()
                except:
                    s = BytesIO()
                if len(image_numpy.shape) >= 4:
                    image_numpy = image_numpy[0]
                scipy.misc.toimage(image_numpy).save(s, format="jpeg")

                img_sum = self.tf.Summary.Image(encoded_image_string=s.getvalue(), height=image_numpy.shape[0], width=image_numpy.shape[1])

                img_summaries.append(self.tf.Summary.Value(tag=label, image=img_sum))


            summary = self.tf.Summary(value=img_summaries)
            self.writer.add_summary(summary, step)

        if self.use_html:
            for label, image_numpy in visuals.items():
                if isinstance(image_numpy, list):
                    for i in range(len(image_numpy)):
                        img_path = os.path.join(self.img_dir, 'epoch%.3d_iter%.3d_%s_%d.png' % (epoch, step, label, i))
                        util.save_image(image_numpy[i], img_path)
                else:
                    img_path = os.path.join(self.img_dir, 'epoch%.3d_iter%.3d_%s.png' % (epoch, step, label))
                    if len(image_numpy.shape) >= 4:
                        image_numpy = image_numpy[0]
                    util.save_image(image_numpy, img_path)


            webpage = html.HTML(self.web_dir, 'Experiment name = %s' % self.name, refresh=5)
            for n in range(epoch, 0, -1):
                webpage.add_header('epoch [%d]' % n)
                ims = []
                txts = []
                links = []

                for label, image_numpy in visuals.items():
                    if isinstance(image_numpy, list):
                        for i in range(len(image_numpy)):
                            img_path = 'epoch%.3d_iter%.3d_%s_%d.png' % (n, step, label, i)
                            ims.append(img_path)
                            txts.append(label+str(i))
                            links.append(img_path)
                    else:
                        img_path = 'epoch%.3d_iter%.3d_%s.png' % (n, step, label)
                        ims.append(img_path)
                        txts.append(label)
                        links.append(img_path)
                if len(ims) < 10:
                    webpage.add_images(ims, txts, links, width=self.win_size)
                else:
                    num = int(round(len(ims)/2.0))
                    webpage.add_images(ims[:num], txts[:num], links[:num], width=self.win_size)
                    webpage.add_images(ims[num:], txts[num:], links[num:], width=self.win_size)
            webpage.save()


    def plot_current_errors(self, errors, step):
        if self.tf_log:
            for tag, value in errors.items():
                value = value.mean().float()
                summary = self.tf.Summary(value=[self.tf.Summary.Value(tag=tag, simple_value=value)])
                self.writer.add_summary(summary, step)


    def print_current_errors(self, epoch, i, errors, t):
        message = '(epoch: %d, iters: %d, time: %.3f) ' % (epoch, i, t)
        for k, v in errors.items():


            v = v.mean().float()
            message += '%s: %.3f ' % (k, v)

        print(message)
        with open(self.log_name, "a") as log_file:
            log_file.write('%s\n' % message)

    def convert_visuals_to_numpy(self, visuals):
        for key, t in visuals.items():
            tile = self.opt.batchSize > 8
            if 'input_label' == key:
                t = util.tensor2label(t, self.opt.label_nc + 2, tile=tile)
            else:
                t = util.tensor2im(t, tile=tile)
            visuals[key] = t
        return visuals

    def materialized_image_name(self, image_path, visual_label):
        short_path = ntpath.basename(image_path)
        stem = os.path.splitext(short_path)[0]
        if not getattr(self.opt, 'save_by_material', False):
            return os.path.join(visual_label, '%s.png' % stem), stem

        material = ''
        sample_stem = stem
        if '__' in stem:
            material, sample_stem = stem.split('__', 1)
        else:
            normalized = image_path.replace('\\', '/')
            parts = [part for part in normalized.split('/') if part]
            if len(parts) >= 3 and parts[-2].endswith('_img'):
                material = parts[-3]

        if material:
            return os.path.join(visual_label, material, '%s.png' % sample_stem), sample_stem
        return os.path.join(visual_label, '%s.png' % sample_stem), sample_stem


    def save_images(self, webpage, visuals, image_path):
        visuals = self.convert_visuals_to_numpy(visuals)

        image_dir = webpage.get_image_dir()
        source_path = image_path[0]
        _, name = self.materialized_image_name(source_path, 'sample')

        webpage.add_header(name)
        ims = []
        txts = []
        links = []

        for label, image_numpy in visuals.items():
            image_name, _ = self.materialized_image_name(source_path, label)
            save_path = os.path.join(image_dir, image_name)
            if self.image_executor is None:
                util.save_image(image_numpy, save_path, create_dir=True)
            else:
                self.image_futures.append(self.image_executor.submit(
                    util.save_image, image_numpy, save_path, True))

            ims.append(image_name)
            txts.append(label)
            links.append(image_name)
        webpage.add_images(ims, txts, links, width=self.win_size)

    def close(self):
        if self.image_executor is not None:
            self.image_executor.shutdown(wait=True)
            for future in self.image_futures:
                future.result()
            self.image_executor = None
            self.image_futures = []
