import json
import os

import numpy as np
import torch
from sklearn.cluster import KMeans

import data
from models.pix2pix_model import Pix2PixModel
from options.material_config import load_material_config
from options.cluster_options import ClusterOptions
from util.torch_perf import (autocast_context, configure_torch_performance,
                             describe_performance_mode)
from util.feature_bank import (GLOBAL_GROUP, bank_manifest,
                               create_grouped_bank)


opt = ClusterOptions().parse(save=False)
configure_torch_performance(torch, opt)
print('[PERF] %s' % describe_performance_mode(torch, opt))
opt.nThreads = max(1, int(opt.nThreads))
opt.batchSize = 1
opt.serial_batches = True
opt.no_flip = True
opt.continue_train = True
opt.mat_balance = False
opt.isTrain = False
opt.feature_encoding_only = True

if not (opt.label_feat or opt.instance_feat):
    raise ValueError('Feature encoding requires --label_feat or --instance_feat.')

material_clusters = load_material_config(opt.mat_cfg) if opt.mat_data else None
save_path = os.path.join(opt.checkpoints_dir, opt.name)
os.makedirs(save_path, exist_ok=True)
data_loader = data.create_dataloader(opt)
dataset_size = len(data_loader)
model = Pix2PixModel(opt)
model.eval()


def empty_label_features():
    return {label: np.zeros((0, opt.feat_num + 1))
            for label in range(opt.label_nc)}


feature_chunks = {}
with torch.inference_mode():
    for i, data_i in enumerate(data_loader):
        material = str(data_i.get('material', [GLOBAL_GROUP])[0])
        feature_chunks.setdefault(
            material, {label: [] for label in range(opt.label_nc)})
        with autocast_context(torch, opt):
            encoded = model(data_i, mode='encode_features')
        for label in range(opt.label_nc):
            if encoded[label].shape[0] > 0:
                feature_chunks[material][label].append(encoded[label])
        print('%d / %d images [%s]' % (i + 1, dataset_size, material))

features_by_material = {}
for material, chunks_by_label in feature_chunks.items():
    features_by_material[material] = empty_label_features()
    for label, chunks in chunks_by_label.items():
        if chunks:
            features_by_material[material][label] = np.concatenate(chunks, axis=0)

if not features_by_material:
    raise ValueError('No samples were loaded for feature clustering.')


def min_area_score_for_label(label):
    if label == opt.background_label_idx:
        return opt.bg_area
    if label == opt.crack_label_idx:
        return opt.crack_area
    return opt.other_area


def filtered_features(raw_feat, label, group):
    min_area_score = min_area_score_for_label(label)
    if min_area_score > 0:
        selected = raw_feat[raw_feat[:, -1] > min_area_score]
        if selected.shape[0] == 0 and raw_feat.shape[0] > 0:
            print('warning: label %d group %s has no features above area score %.4f; '
                  'using all features instead' % (label, group, min_area_score))
            selected = raw_feat
    else:
        selected = raw_feat
    return selected[:, :-1]


def automatic_cluster_count(label):
    return opt.bg_k if label == opt.background_label_idx else opt.crack_k


def fit_clusters(feat, requested, label, group, grouped):
    if feat.shape[0] == 0:
        return None
    count = min(feat.shape[0], requested)
    if count < requested:
        print('warning: label %d group %s requested %d clusters but has only %d '
              'features; using %d' % (label, group, requested, feat.shape[0], count))
    print('label %d group %s: clustering %d features into %d clusters' %
          (label, group, feat.shape[0], count))
    return KMeans(n_clusters=count, random_state=opt.cluster_seed,
                  n_init=10 if grouped else 'auto').fit(feat).cluster_centers_


if not opt.mat_data:
    combined = empty_label_features()
    for material_features in features_by_material.values():
        for label in range(opt.label_nc):
            combined[label] = np.append(combined[label], material_features[label], axis=0)
    np.save(os.path.join(save_path, 'features.npy'), combined)

    bank = {}
    for label in range(opt.label_nc):
        feat = filtered_features(combined[label], label, GLOBAL_GROUP)
        fitted = fit_clusters(
            feat, automatic_cluster_count(label), label, GLOBAL_GROUP, grouped=False)
        if fitted is not None:
            bank[label] = fitted
else:
    np.save(os.path.join(save_path, 'features_by_material.npy'), features_by_material)
    centers = {label: {} for label in range(opt.label_nc)}
    sample_counts = {label: {} for label in range(opt.label_nc)}


    grouped_labels = {
        opt.background_label_idx: 'k',
        opt.crack_label_idx: 'ck',
    }
    for material, requested in material_clusters.items():
        for label, count_key in grouped_labels.items():
            if label < 0 or label >= opt.label_nc:
                continue
            feat = filtered_features(features_by_material[material][label],
                                     label, material)
            fitted = fit_clusters(
                feat, requested[count_key], label, material, grouped=True)
            if fitted is not None:
                centers[label][material] = fitted
                sample_counts[label][material] = int(feat.shape[0])


    for label in range(opt.label_nc):
        if label in grouped_labels:
            continue
        raw = np.concatenate(
            [features[label] for features in features_by_material.values()], axis=0)
        feat = filtered_features(raw, label, GLOBAL_GROUP)
        fitted = fit_clusters(
            feat, automatic_cluster_count(label), label, GLOBAL_GROUP, grouped=True)
        if fitted is not None:
            centers[label][GLOBAL_GROUP] = fitted
            sample_counts[label][GLOBAL_GROUP] = int(feat.shape[0])

    bank = create_grouped_bank(centers, sample_counts, {
        'mat_data': True,
        'crack_by_material': True,
        'random_state': opt.cluster_seed,
        'background_label_idx': opt.background_label_idx,
        'crack_label_idx': opt.crack_label_idx,
    })

output_name = opt.cluster_out or 'features_clustered.npy'
cluster_path = output_name if os.path.isabs(output_name) else os.path.join(save_path, output_name)
if not cluster_path.lower().endswith('.npy'):
    cluster_path += '.npy'
os.makedirs(os.path.dirname(cluster_path), exist_ok=True)
np.save(cluster_path, bank)
manifest_path = os.path.splitext(cluster_path)[0] + '.json'
with open(manifest_path, 'w', encoding='utf-8') as handle:
    json.dump(bank_manifest(bank), handle, ensure_ascii=False, indent=2)
print('saving clusters to %s' % cluster_path)
print('saving readable manifest to %s' % manifest_path)
