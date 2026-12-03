FORMAT = 'crackcraft.material_features'
VERSION = 2
GLOBAL_GROUP = '__global__'


def is_grouped_bank(bank):
    return isinstance(bank, dict) and bank.get('__format__') == FORMAT


def create_grouped_bank(centers, sample_counts, settings=None):
    return {
        '__format__': FORMAT,
        '__version__': VERSION,
        'centers': centers,
        'sample_counts': sample_counts,
        'settings': settings or {},
    }


def groups_for_label(bank, label):
    if not is_grouped_bank(bank):
        centers = bank.get(label) if isinstance(bank, dict) else None
        return {GLOBAL_GROUP: centers} if centers is not None else {}
    return bank.get('centers', {}).get(label, {})


def available_materials(bank, label):
    return sorted(name for name in groups_for_label(bank, label)
                  if name != GLOBAL_GROUP)


def select_centers(bank, label, requested_material, rng):
    groups = groups_for_label(bank, label)
    if not groups:
        return None, None
    if not is_grouped_bank(bank):
        return groups[GLOBAL_GROUP], None

    requested = str(requested_material or '').strip()
    if requested and requested not in ('random', 'from_data'):
        if requested in groups:
            return groups[requested], requested
        if GLOBAL_GROUP in groups:
            return groups[GLOBAL_GROUP], GLOBAL_GROUP
        available = ', '.join(sorted(groups)) or '(none)'
        raise ValueError('Material %r has no clusters for label %d. Available: %s' %
                         (requested, label, available))

    candidates = sorted(name for name in groups if name != GLOBAL_GROUP)
    if not candidates:
        return groups.get(GLOBAL_GROUP), GLOBAL_GROUP
    selected = str(rng.choice(candidates))
    return groups[selected], selected


def bank_manifest(bank):
    if not is_grouped_bank(bank):
        return {
            'format': 'legacy',
            'labels': {str(label): {'clusters': int(centers.shape[0])}
                       for label, centers in bank.items()},
        }
    labels = {}
    for label, groups in bank.get('centers', {}).items():
        labels[str(label)] = {
            name: {
                'clusters': int(centers.shape[0]),
                'samples': int(bank.get('sample_counts', {}).get(label, {}).get(name, 0)),
            }
            for name, centers in groups.items()
        }
    return {
        'format': FORMAT,
        'version': VERSION,
        'settings': bank.get('settings', {}),
        'labels': labels,
    }
