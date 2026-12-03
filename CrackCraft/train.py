import random
import sys
import numpy as np
import torch
from collections import OrderedDict
from options.train_options import TrainOptions
import data
from util.iter_counter import IterationCounter
from util.torch_perf import configure_torch_performance, describe_performance_mode
from util.visualizer import Visualizer
from trainers.pix2pix_trainer import Pix2PixTrainer


opt = TrainOptions().parse()
random.seed(opt.seed)
np.random.seed(opt.seed)
torch.manual_seed(opt.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(opt.seed)
if opt.deterministic:
    torch.use_deterministic_algorithms(True, warn_only=True)
    if hasattr(torch.backends, 'cudnn'):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    opt.cudnn_benchmark = False
print('[REPRO] training seed=%d deterministic=%s' % (opt.seed, opt.deterministic))
configure_torch_performance(torch, opt)
print('[PERF] %s' % describe_performance_mode(torch, opt))


print(' '.join(sys.argv))


dataloader = data.create_dataloader(opt)


trainer = Pix2PixTrainer(opt)


iter_counter = IterationCounter(opt, len(dataloader))


visualizer = Visualizer(opt)

if opt.use_vae and hasattr(opt, 'kld_warmup_epochs') and opt.kld_warmup_epochs > 0:
    kld_target = opt.lambda_kld
    print('KL Annealing enabled: warmup over %d epochs, target lambda_kld = %.4f' %
          (opt.kld_warmup_epochs, kld_target))
else:
    kld_target = None
for epoch in iter_counter.training_epochs():
    iter_counter.record_epoch_start(epoch)


    if kld_target is not None:
        if epoch <= opt.kld_warmup_epochs:
            opt.lambda_kld = kld_target * (epoch / opt.kld_warmup_epochs)
        else:
            opt.lambda_kld = kld_target
        if epoch % 10 == 0 or epoch <= 5:
            print('[KL Annealing] epoch %d, lambda_kld = %.6f' % (epoch, opt.lambda_kld))


    for i, data_i in enumerate(dataloader, start=iter_counter.epoch_iter):
        iter_counter.record_one_iteration()


        if i % opt.D_steps_per_G == 0:
            trainer.run_generator_one_step(data_i)


        trainer.run_discriminator_one_step(data_i)


        if iter_counter.needs_printing():
            losses = trainer.get_latest_losses()
            visualizer.print_current_errors(epoch, iter_counter.epoch_iter,
                                            losses, iter_counter.time_per_iter)
            visualizer.plot_current_errors(losses, iter_counter.total_steps_so_far)

        if iter_counter.needs_displaying():
            visuals = OrderedDict([('input_label', data_i['label']),
                                   ('synthesized_image', trainer.get_latest_generated()),
                                   ('real_image', data_i['image'])])
            visualizer.display_current_results(visuals, epoch, iter_counter.total_steps_so_far)

        if iter_counter.needs_saving():
            print('saving the latest model (epoch %d, total_steps %d)' %
                  (epoch, iter_counter.total_steps_so_far))
            trainer.save('latest')
            iter_counter.record_current_iter()

    trainer.update_learning_rate(epoch)
    iter_counter.record_epoch_end()

    if epoch % opt.save_epoch_freq == 0 or \
       epoch == iter_counter.total_epochs:
        print('saving the model at the end of epoch %d, iters %d' %
              (epoch, iter_counter.total_steps_so_far))
        trainer.save('latest')
        trainer.save(epoch)

print('Training was successfully finished.')
