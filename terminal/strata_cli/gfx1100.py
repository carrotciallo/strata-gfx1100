"""Local Qwen4 service. The systemd unit and CLI share one volatile selection."""
import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from contextlib import ExitStack
from http.client import HTTPConnection, HTTPException
from pathlib import Path

from strata_cli import monitor_commands

ROOT = Path(__file__).resolve().parents[1]
UNIT = 'strata-qwen4.service'
URL = 'http://127.0.0.1:8080'
STATE = Path(os.environ.get('XDG_RUNTIME_DIR', f'/run/user/{os.getuid()}')) / 'strata-qwen4'
SPILL = ROOT.parent / 'Strata-data/conversation-spill'
MODELS = {'abl': 'abliterated-ud-q3-k-xl'}
NAMES = {'abl': 'abliterated'}
LIMIT = {'abl': 32768}


def add_commands(sp: argparse._SubParsersAction) -> None:
    for name, help_text in [('status', 'service, model and memory'), ('start', 'start lazy server'),
                            ('stop', 'stop server'), ('restart', 'restart selected server'),
                            ('load', 'load selected model'), ('unload', 'wait and release VRAM')]:
        sp.add_parser(name, help=help_text)
    model = sp.add_parser('model', help='list or select model (abl)')
    model.add_argument('target', nargs='?', choices=[*MODELS, *NAMES.values()])
    cache = sp.add_parser('cache', help='SSD conversation caches')
    clear = cache.add_subparsers(dest='action').add_parser('clear', help='remove inactive spill files only')
    clear.add_argument('target', choices=[*MODELS, 'all'])
    cfg = sp.add_parser('config', help='inspect or validate Qwen4 profiles')
    cfg.add_argument('target', nargs='?', choices=[*MODELS, 'check', 'diff'])
    log = sp.add_parser('log', help='selected engine, service or request logs')
    log.add_argument('-f', '--follow', action='store_true')
    logs = log.add_subparsers(dest='log_command')
    service = logs.add_parser('service', help='systemd journal')
    service.add_argument('-f', '--follow', action='store_true', default=argparse.SUPPRESS)
    monitor_commands.add_logs(logs, name='requests')


def profile(key: str) -> Path:
    return ROOT / f'strata-qwen4-35b-a3b-custom-qwen4-{MODELS[key]}.json'


def selected() -> str:
    try:
        key = (STATE / 'model').read_text().strip()
    except FileNotFoundError:
        return 'abl'
    if key not in MODELS:
        raise ValueError('invalid model selection')
    return key


def select(key: str) -> None:
    tmp = STATE / 'model.new'
    tmp.write_text(key + '\n')
    tmp.replace(STATE / 'model')


def settings(key: str, check: bool = False) -> dict:
    cfg = json.loads(profile(key).read_text())
    args = cfg['args']
    if not isinstance(args, list) or not all(isinstance(x, str) for x in args):
        raise ValueError('invalid engine arguments')
    flags = {k: v for k, v in zip(args, args[1:], strict=False) if k.startswith('--') and not v.startswith('--')}
    if check:
        required = {'--conversation-spill-dir': str(SPILL / NAMES[key]),
                    '--conversation-spill-mib': str(LIMIT[key])}
        if (cfg['model_name'] != 'qwen4' or cfg['port'] != 8080 or '--conversation-spill-persist' not in args
                or any(x.startswith(('--control-vector', '--cvec', '--lora')) for x in args)
                or any(flags.get(k) != v or args.count(k) != 1 for k, v in required.items())
                or Path(flags['--pack']).name != profile(key).stem.removeprefix('strata-')
                or Path(flags['--native']).parent.name != cfg['base_model']
                or NAMES[key] not in cfg['base_model'].lower()):
            raise ValueError(f'{key}: model, steering, port or cache mismatch')
        if not os.access(cfg['exe'], os.X_OK):
            raise ValueError(f'{key}: engine unavailable')
        for path in [Path(flags['--pack']) / 'index.txt', Path(cfg['tokenizer']), Path(cfg['vision']['mmproj']),
                     Path(cfg['vision']['exe']), Path(cfg['qwen4_mtp']) / 'dense.bin',
                     *(Path(flags[f]) for f in ('--native', '--native-dense-gguf', '--ple-gguf', '--expert-profile'))]:
            if not path.exists():
                raise FileNotFoundError(path)
        folder = SPILL / NAMES[key]
        if folder.resolve() != folder or SPILL.resolve() != SPILL:
            raise ValueError(f'unsafe spill path: {folder}')
    return {'config': str(profile(key)), 'api': cfg['model_name'], 'model': cfg['base_model'],
            'log': cfg['log'], 'drafting': cfg['drafting'], 'backend': cfg['backend'],
            **{k: flags.get('--' + k) for k in ('kv', 'kv-resident', 'max-context', 'prefill', 'vram-reserve-mib',
                                                'conversation-spill-dir', 'conversation-spill-mib')}}


def control(action: str) -> None:
    subprocess.run(['systemctl', '--user', action, UNIT], check=True)


def running() -> bool:
    result = subprocess.run(['systemctl', '--user', 'is-active', UNIT], capture_output=True, text=True)
    state = result.stdout.strip()
    if state not in ('active', 'inactive', 'failed'):
        raise ValueError(f'{UNIT}: {state or result.stderr.strip()}')
    return state == 'active'


def api(path: str, post: bool = False) -> dict:
    conn = HTTPConnection('127.0.0.1', 8080, timeout=330 if post else 3)
    try:
        conn.request('POST' if post else 'GET', path, b'{}' if post else None, {'Content-Type': 'application/json'})
        with conn.getresponse() as reply:
            if reply.status != 200:
                raise ValueError(f'{path}: HTTP {reply.status}; check strata log service')
            return json.load(reply)
    finally:
        conn.close()


def ready(key: str, load: bool) -> None:
    deadline = time.monotonic() + 30
    while True:
        try:
            health = api('/health')
            break
        except OSError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.4)
    pid = subprocess.check_output(['systemctl', '--user', 'show', UNIT, '-p', 'MainPID', '--value'], text=True).strip()
    argv = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
    if os.fsencode(profile(key)) not in argv or health.get('model') != 'qwen4':
        raise ValueError(f'{key}: wrong service profile')
    if load and not health['loaded']:
        api('/load', True)
    if load and not api('/health')['loaded']:
        raise ValueError(f'{key}: engine not loaded')


def switch(key: str) -> None:
    settings(key, check=True)
    old = selected()
    active = running()
    if active and old == key:
        ready(key, True)
        return
    loaded = active and api('/health')['loaded']
    if active:
        api('/unload?wait=1', True)
    try:
        if active:
            control('stop')
        select(key)
        control('start')
        ready(key, True)
    except (Exception, KeyboardInterrupt) as failure:
        print(f'{key} failed: {failure}; restoring {old}', file=sys.stderr)
        control('stop')
        select(old)
        if active:
            control('start')
            ready(old, loaded)
        raise


def cache_usage(keys: list[str], clear: bool) -> None:
    with ExitStack() as stack:
        files = []
        for key in keys:
            folder = SPILL / NAMES[key]
            if folder.resolve() != folder:
                raise ValueError(f'unsafe spill path: {folder}')
            size = 0
            for fp in folder.glob('fp-*'):
                if not re.fullmatch(r'fp-[0-9a-f]{16}', fp.name) or fp.is_symlink() or not fp.is_dir():
                    continue
                if clear:
                    fd = os.open(fp / '.lock', os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
                    stack.callback(os.close, fd)
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        raise ValueError(f'{key} cache in use; run strata unload first') from None
                for path in fp.iterdir():
                    if re.fullmatch(r'conv-\d+\.(meta|session)', path.name) and not path.is_symlink() and path.is_file():
                        size += path.stat().st_size
                        files.append(path)
            print(f'{key:4} {size / 2**20:.1f} / {LIMIT[key]} MiB  {folder}')
        if clear:
            for path in files:
                path.unlink()
            print(f'Cleared {len(files)} cache files')


def run(a: argparse.Namespace) -> int:
    try:
        STATE.mkdir(mode=0o700, exist_ok=True)
        if a.command in ('start', 'stop', 'restart', 'model', 'load', 'unload', 'cache'):
            with (STATE / 'lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if a.command == 'model':
                    if a.target:
                        key = next(k for k, name in NAMES.items() if a.target in (k, name))
                        switch(key)
                    current = selected()
                    loaded = running() and api('/health')['loaded']
                    for key, name in MODELS.items():
                        state = ('loaded' if loaded else 'selected') if current == key else 'standby'
                        print(f'{key:4} {name:26} {state}' + (' (default)' if key == 'abl' else ''))
                elif a.command == 'cache':
                    clear = a.action == 'clear'
                    cache_usage([a.target] if clear and a.target != 'all' else list(MODELS), clear)
                elif a.command in ('load', 'unload'):
                    if a.command == 'load':
                        ready(selected(), True)
                        print('loaded')
                    else:
                        print(api('/unload?wait=1', True)['status'])
                else:
                    control(a.command)
                    if a.command != 'stop':
                        ready(selected(), False)
            return 0
        key = selected()
        if a.command == 'config':
            if a.target in ('diff', 'check'):
                checked = {k: settings(k, check=True) for k in MODELS}
                if a.target == 'check':
                    print(f"{', '.join(checked)}: OK")
                elif len(checked) < 2:
                    print(f"only one model configured: {', '.join(checked)}")
                else:
                    keys = list(checked)
                    first = checked[keys[0]]
                    for field, value in first.items():
                        if any(checked[k][field] != value for k in keys[1:]):
                            print(f"{field}: " + ' '.join(f'{k}={checked[k][field]}' for k in keys))
            else:
                print(json.dumps(settings(a.target or key), indent=2))
        elif a.command == 'log':
            args = (['journalctl', '--user', '-u', UNIT, '--no-pager', '-n', '40'] if a.log_command == 'service'
                    else ['tail', '-n', '40', settings(key)['log']])
            return subprocess.call(args + (['-f'] if a.follow else []))
        elif a.command == 'status':
            active = running()
            print(f"service {'active' if active else 'stopped'}  {URL}/v1")
            print(f'selected {key}  {MODELS[key]}')
            if active:
                h = api('/health')
                print(f"{h['model']} {'loaded' if h['loaded'] else 'unloaded'}  context {h['max_context']}")
                if h['loaded']:
                    m = api('/metrics')
                    eng, ram = m['engine'], m['conversation_cache']
                    print(f"KV {eng.get('kv')} resident {eng.get('kv_resident')}  spec {eng.get('spec')}")
                    print(f"RAM cache {ram['bytes'] / 2**20:.1f} / {ram['budget_mib']} MiB")
            for used in Path('/sys/class/drm').glob('card*/device/mem_info_vram_used'):
                total = used.with_name('mem_info_vram_total')
                print(f'VRAM {int(used.read_text()) >> 20} / {int(total.read_text()) >> 20} MiB')
            cache_usage(list(MODELS), False)
        return 0
    except (HTTPException, OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        print(f'strata: {exc}', file=sys.stderr)
    except KeyboardInterrupt:
        return 130
    return 1


if __name__ == '__main__':
    try:
        key = selected()
        settings(key, check=True)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        sys.exit(f'Invalid Qwen4 profile: {exc}')
    os.execv(sys.executable, [sys.executable, str(ROOT / 'serve/server.py'), '--engine', 'strata',
                             '--config', str(profile(key)), '--port', '8080', '--lazy', '--idle-unload', '900',
                             '--shutdown-timeout', '300'])
