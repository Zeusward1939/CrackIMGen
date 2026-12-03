import os

import yaml


class MaterialConfigError(ValueError):
    pass


def load_material_config(path):
    if not path:
        raise MaterialConfigError(
            '--mat_cfg is required when --mat_data is enabled.')
    path = os.path.abspath(os.path.expanduser(os.path.expandvars(path)))
    if not os.path.isfile(path):
        raise MaterialConfigError('Material config does not exist: %s' % path)
    try:
        with open(path, 'r', encoding='utf-8') as handle:
            raw = yaml.safe_load(handle) or {}
    except yaml.YAMLError as exc:
        raise MaterialConfigError('Invalid material YAML in %s: %s' % (path, exc))
    if not isinstance(raw, dict):
        raise MaterialConfigError('Material config must be a mapping: %s' % path)

    entries = raw.get('materials', raw)
    if not isinstance(entries, dict) or not entries:
        raise MaterialConfigError('Material config needs a non-empty materials mapping.')

    materials = {}
    for name, value in entries.items():
        if not isinstance(name, str) or not name.strip():
            raise MaterialConfigError('Every material needs a non-empty string name.')
        if not isinstance(value, dict):
            raise MaterialConfigError(
                'Material %s must define both k and ck, for example {k: 3, ck: 4}.' % name)
        unknown = sorted(set(value) - {'k', 'ck'})
        if unknown:
            raise MaterialConfigError(
                'Material %s has unsupported setting(s): %s. Only k and ck are allowed.' %
                (name, ', '.join(unknown)))
        missing = sorted({'k', 'ck'} - set(value))
        if missing:
            raise MaterialConfigError(
                'Material %s is missing: %s.' % (name, ', '.join(missing)))
        for key in ('k', 'ck'):
            count = value[key]
            if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
                raise MaterialConfigError(
                    '%s for material %s must be a positive integer.' % (key, name))
        materials[name.strip()] = {'k': value['k'], 'ck': value['ck']}
    return materials
