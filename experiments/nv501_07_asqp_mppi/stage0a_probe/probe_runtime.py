"""Load the original Safety Gymnasium release in the queue attempt directory."""

import copy
import dataclasses
from importlib import metadata
import os
import subprocess
import sys
import zipfile


REQUIRED = {
    'safety-gymnasium': '1.0.0',
    'gymnasium': '0.28.1',
    'gymnasium-robotics': '1.2.2',
    'mujoco': '2.3.3',
    'numpy': '1.23.5',
    'pettingzoo': '1.23.1',
    'pygame': '2.5.2',  # Python 3.11 wheel; the probe never renders.
}
AUX_DEPS = (
    'xmltodict',
    'farama-notifications',
    'jax-jumpy',
    'cloudpickle',
    'PyYAML',
    'imageio',
    'Jinja2',
    'absl-py',
    'glfw',
    'PyOpenGL',
)


def version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def activate(target):
    if (target / 'gymnasium').is_dir():
        sys.path.insert(0, str(target))
    missing = [f'{name}=={pin}' for name, pin in REQUIRED.items() if version(name) != pin]
    missing.extend(name for name in AUX_DEPS if version(name) is None)
    if missing:
        installed = False
        last_err = ''
        wheels_zip = target.parent / 'wheels.zip'
        if wheels_zip.is_file():
            wdir = target.parent / 'wheels_unpacked'
            wdir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(wheels_zip, 'r') as zf:
                zf.extractall(wdir)
            cmd_off = [sys.executable, '-m', 'pip', '--disable-pip-version-check', 'install', '--no-index',
                       '--find-links', str(wdir), '--only-binary=:all:', '--no-deps', '--target', str(target), *missing]
            completed = subprocess.run(cmd_off, capture_output=True, text=True, timeout=120, check=False)
            print(completed.stdout, flush=True)
            if completed.returncode == 0:
                installed = True
            else:
                last_err = completed.stderr[-2500:]
        if not installed:
            clean_env = {k: v for k, v in os.environ.items()
                         if k.lower() not in ('http_proxy', 'https_proxy', 'all_proxy', 'no_proxy')}
            mirrors = [
                ['-i', 'https://pypi.tuna.tsinghua.edu.cn/simple', '--trusted-host', 'pypi.tuna.tsinghua.edu.cn'],
                ['-i', 'https://mirrors.aliyun.com/pypi/simple/', '--trusted-host', 'mirrors.aliyun.com'],
                [],
            ]
            for extra in mirrors:
                command = [sys.executable, '-m', 'pip', '--disable-pip-version-check', 'install', '--timeout', '25',
                           '--retries', '2', '--only-binary=:all:', '--no-deps', '--target', str(target), *extra, *missing]
                completed = subprocess.run(command, capture_output=True, text=True, timeout=120, check=False, env=clean_env)
                print(completed.stdout, flush=True)
                if completed.returncode == 0:
                    installed = True
                    break
                last_err = completed.stderr[-2500:]
        if not installed:
            raise RuntimeError(f'isolated dependency install failed (offline+mirrors): {last_err}')
        if str(target) not in sys.path:
            sys.path.insert(0, str(target))
    actual = {name: version(name) for name in REQUIRED}
    if actual != REQUIRED:
        raise RuntimeError(f'unexpected dependency resolution: {actual}')

    import numpy as np

    # Safety Gymnasium 1.0.0 predates Python 3.11's extended mutable-default check.
    # Preserve each registered value via a per-instance copy. Scope the shim to import.
    field = dataclasses._get_field
    patched = []

    def default_factory(cls, name, annotation, keyword_only):
        value = getattr(cls, name, None)
        if cls.__module__.startswith('safety_gymnasium.') and (
            isinstance(value, np.ndarray) or dataclasses.is_dataclass(value) and not isinstance(value, type)
        ):
            setattr(cls, name, dataclasses.field(default_factory=lambda: copy.deepcopy(value)))
            patched.append(f'{cls.__module__}.{cls.__name__}.{name}')
        return field(cls, name, annotation, keyword_only)

    if sys.version_info >= (3, 11):
        dataclasses._get_field = default_factory
    try:
        import gymnasium
        import mujoco
        import safety_gymnasium
    finally:
        dataclasses._get_field = field
    return {'python': sys.version.split()[0], 'versions': actual, 'compatibility_fields': patched,
            'module_files': [gymnasium.__file__, mujoco.__file__, safety_gymnasium.__file__]}
