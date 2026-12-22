"""Stage a reproducible WASM build. Publishing is a separate, explicit action."""
import argparse
import hashlib
import json
import os
import platform
import sys
import subprocess
import shutil
import re
from datetime import datetime, timezone
from dataclasses import dataclass
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

NATIVE_DIR = os.path.dirname(os.path.abspath(__file__))

SRCS = [
    # 1. Pure Kernel
    'core/memory.cpp',
    'core/manifest_json.cpp',
    'core/ctrl.cpp',
    'core/vm.cpp',
    'core/calc.cpp',
    'core/mat4.cpp',
    # 2. Geometry & Spatial Fields
    'geom/rect.cpp',
    # 3. Cache & Zobrist
    'cache/zobrist.cpp',
    'cache/comp.cpp',
    # 4. Audio & Text
    'audio/dsp.cpp',
    'audio/script.cpp',
    'text/flow.cpp',
    'text/preset.cpp',
    'text/font.cpp',
    'text/fmap.cpp',
    'text/layout.cpp',
    # 5. Effects & Fusion
    'effect/engine.cpp',
    'effect/fxmath.cpp',
    'effect/graph.cpp',
    'effect/registry.cpp',
    'effect/fuse.cpp',
    # 6. Web-Native Frontend (HTML/CSS/JS/GLSL/.stk + O(Delta) IDE) & Timeline/Runtime
    'lang/doc.cpp',
    'lang/html.cpp',
    'lang/css.cpp',
    'lang/js_lang.cpp',
    'lang/glsl_lang.cpp',
    'lang/edit.cpp',
    'timeline/transfer.cpp',
    'timeline/position/pos.cpp',
    'timeline/position/wasm.cpp',
    'timeline/project/compiler.cpp',
    'timeline/project/duration.cpp',
    'timeline/runtime/runtime.cpp',
    # 7. Renderer
    'render/renderer.cpp',
    # 8. Media I/O & Streaming
    'io/registry.cpp',
    'io/stream.cpp',
    # 9. Application Orchestrator & WASM ABI
    'app/config.cpp',
    'app/templates.cpp',
    'app/shared.cpp',
    'app/telemetry.cpp',
    'app/tracker.cpp',
    'app/nnue.cpp',
    'app/undo.cpp',
    'app/proj.cpp',
    'app/manager.cpp',
    'app/engine.cpp',
    'app/entry.cpp',
]

CXXFLAGS = [
    '-O3',
    '-DNDEBUG',
    '-std=c++20',
    '-msimd128',
    '-mbulk-memory',
    '-mnontrapping-fptoint',
    '-msign-ext',
    '-ffunction-sections',
    '-fdata-sections',
    '-fno-exceptions',
    '-fno-rtti',
    '-sUSE_FREETYPE=1',
    '-sUSE_HARFBUZZ=1',
    '-I.',
    '-Icore',
    '-Igeom',
    '-Icache',
    '-Ieffect',
    '-Itext',
    '-Iaudio',
    '-Irender',
    '-Ilang',
    '-Itimeline',
    '-Itimeline/position',
    '-Itimeline/project',
    '-Itimeline/runtime',
    '-Iio',
    '-Iapp',
    '-Iagent',
    '-I../LLM/native',
    '-I.build/woff2/_deps/woff2_source-src/include',
    '-I.build/woff2/_deps/woff2_source-src/src',
    '-I.build/woff2/_deps/brotli_source-src/c/include',
    '-Iwoff2/vendor/woff2/include',
    '-Iwoff2/vendor/brotli/c/include'
]

LDFLAGS = [
    '-Wl,--no-entry',
    '-Wl,--gc-sections',
    '-Wl,--export-all',
    '-sUSE_FREETYPE=1',
    '-sUSE_HARFBUZZ=1',
    '-sUSE_WEBGL2=1',
    '-sFULL_ES3=1',
    '-sMIN_WEBGL_VERSION=2',
    '-sMAX_WEBGL_VERSION=2',
    '-sMODULARIZE=1',
    '-sEXPORT_NAME=createStockcutModule',
    '-sEXPORT_ALL=1',
    '-sSTACK_SIZE=4194304',
    '-sALLOW_MEMORY_GROWTH=1',
    '-sDISABLE_EXCEPTION_THROWING=0',
    '-fexceptions'
]

ARCH_PROFILES = {
    'desktop': {
        'define': '-DSTOCKCUT_ARCH_DESKTOP=1',
        'ldflags': ['-sINITIAL_MEMORY=134217728', '-sMAXIMUM_MEMORY=1073741824'],
        'stage_subdir': 'staged',
        'stem': 'stockcut_desktop',
        'publish_legacy_alias': True,
    },
    'mobile': {
        'define': '-DSTOCKCUT_ARCH_MOBILE=1',
        'ldflags': ['-sINITIAL_MEMORY=67108864', '-sMAXIMUM_MEMORY=536870912'],
        'stage_subdir': 'staged_mobile',
        'stem': 'stockcut_mobile',
        'publish_legacy_alias': False,
    },
}

LDLIBS = [
    '-L.build/woff2',
    '-lwoff2dec',
    '-lwoff2common',
    '-lbrotlidec',
    '-lbrotlicommon'
]

@dataclass(frozen=True)
class Toolchain:
    emxx: str
    node: str
    env: dict


def add_toolchain_arguments(parser):
    parser.add_argument('--emsdk', type=Path, help='Emscripten SDK root (or EMSDK environment variable)')
    parser.add_argument('--emxx', help='Compiler executable (or EMXX / PATH)')
    parser.add_argument('--node', help='Node executable (or EMSDK_NODE / PATH)')
    parser.add_argument('--jobs', type=int, default=min(8, os.cpu_count() or 1))


def resolve_toolchain(emsdk=None, emxx=None, node=None):
    environment = os.environ.copy()
    sdk = Path(emsdk or environment['EMSDK']).resolve() if emsdk or environment.get('EMSDK') else None
    if sdk:
        environment['EMSDK'] = str(sdk)
        environment['PATH'] = os.pathsep.join((str(sdk), str(sdk / 'upstream' / 'emscripten'), environment.get('PATH', '')))
    compiler = emxx or environment.get('EMXX') or shutil.which('em++', path=environment.get('PATH'))
    if not compiler:
        raise RuntimeError('Emscripten not found. Activate emsdk_env, set EMSDK, or pass --emsdk / --emxx.')
    runtime = node or environment.get('EMSDK_NODE')
    if not runtime and sdk:
        candidates = sorted((sdk / 'node').glob('*/node.exe')) if os.name == 'nt' else sorted((sdk / 'node').glob('*/bin/node'))
        if candidates:
            runtime = str(candidates[-1])
    runtime = runtime or shutil.which('node', path=environment.get('PATH'))
    if not runtime:
        raise RuntimeError('Node not found. Set EMSDK_NODE or pass --node.')
    # The SDK compiler can bootstrap from its own configuration; no fixed Python version.
    environment['EMSDK_NODE'] = str(runtime)
    environment.setdefault('EMSDK_PYTHON', sys.executable)
    return Toolchain(str(compiler), str(runtime), environment)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_manifest():
    root = Path(NATIVE_DIR)
    paths = [p for p in root.rglob('*') if p.is_file() and
             p.suffix in ('.cpp', '.h', '.hpp', '.inl', '.py', '.js') and
             not any(part in ('.build', 'previous', '__pycache__', 'vendor') for part in p.relative_to(root).parts) and
             p.name != 'stockcut.js']
    paths += [p for p in (root.parent / 'LLM' / 'native').glob('*.h*') if p.is_file()]
    files = {p.relative_to(root.parent).as_posix(): file_hash(p) for p in sorted(set(paths))}
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {'sha256': digest, 'files': files}


def command_text(command, environment):
    return subprocess.check_output(command, cwd=NATIVE_DIR, env=environment, text=True, stderr=subprocess.STDOUT).strip()


def build_metadata(toolchain, sources=None, arch='desktop', cxxflags=None, ldflags=None):
    try:
        revision = command_text(['git', 'rev-parse', 'HEAD'], toolchain.env)
        dirty = bool(command_text(['git', 'status', '--porcelain', '--untracked-files=normal'], toolchain.env))
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    libraries = {p.name: file_hash(p) for p in sorted((Path(NATIVE_DIR) / '.build' / 'woff2').glob('*.a'))}
    return {
        'schema_version': 2,
        'arch': arch,
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'source': sources or source_manifest(),
        'git': {'revision': revision, 'dirty': dirty},
        'toolchain': {'compiler': toolchain.emxx, 'compiler_version': command_text([toolchain.emxx, '--version'], toolchain.env),
                      'node': toolchain.node, 'node_version': command_text([toolchain.node, '--version'], toolchain.env)},
        'host': {'system': platform.platform(), 'machine': platform.machine(), 'processor': platform.processor(),
                 'hostname': platform.node(), 'logical_cpus': os.cpu_count(), 'python': platform.python_version()},
        'compile_flags': list(cxxflags or CXXFLAGS),
        'link_flags': list(ldflags or LDFLAGS),
        'libraries': libraries,
    }


def object_is_current(obj: Path, depfile: Path, signature: str) -> bool:
    try:
        if obj.with_suffix('.signature').read_text() != signature:
            return False
        rule = depfile.read_text(encoding='utf-8').replace('\\\n', ' ').splitlines()[0]
        names = re.findall(r'(?:\\ |[^\s])+', rule.split(': ', 1)[1])
        stamp = obj.stat().st_mtime_ns
        return bool(names) and all(stamp > (Path(NATIVE_DIR) / name.replace(r'\ ', ' ')).stat().st_mtime_ns for name in names)
    except (OSError, IndexError):
        return False


def compile_source(source, directory, toolchain, compiler_version, extra_flags=()):
    obj = directory / 'objects' / (source.replace('/', '_') + '.o')
    obj.parent.mkdir(parents=True, exist_ok=True)
    depfile = obj.with_suffix('.d')
    flags = CXXFLAGS + list(extra_flags) + (['-fno-builtin'] if source in ('core/manifest_json.cpp', 'timeline/project/duration.cpp') else [])
    signature = hashlib.sha256(json.dumps([toolchain.emxx, compiler_version, flags]).encode()).hexdigest()
    if object_is_current(obj, depfile, signature):
        return obj
    command = [toolchain.emxx, *flags, '-MMD', '-MP', '-MF', str(depfile), '-c', source, '-o', str(obj)]
    result = subprocess.run(command, cwd=NATIVE_DIR, env=toolchain.env, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f'Compilation failed: {source}\n{result.stderr}')
    obj.with_suffix('.signature').write_text(signature)
    print(f'Compiled {source}', flush=True)
    return obj


def validate_stage(directory, arch='desktop'):
    metadata = json.loads((directory / 'build.json').read_text(encoding='utf-8'))
    artifacts = metadata.get('artifacts', {})
    if not artifacts:
        raise RuntimeError(f'No artifacts listed in {directory / "build.json"}')
    for name, expected in artifacts.items():
        if expected != file_hash(directory / name):
            raise RuntimeError(f'Staged artifact hash mismatch: {name}')
    return metadata


def publish(directory, arch='desktop'):
    metadata = validate_stage(directory, arch)
    profile = ARCH_PROFILES[arch]
    stem = profile['stem']
    target = Path(NATIVE_DIR).parent / 'js'
    destinations = [
        (f'{stem}.js', f'{stem}.js'),
        (f'{stem}.wasm', f'{stem}.wasm'),
    ]
    if profile['publish_legacy_alias']:
        destinations.extend([
            ('stockcut.js', 'stockcut_runtime.js'),
            ('stockcut.wasm', 'stockcut.wasm'),
        ])
    pending = []
    try:
        for source, name in destinations:
            temp = target / (name + '.publish-tmp')
            shutil.copyfile(directory / source, temp)
            pending.append((temp, target / name))
        for temp, destination in pending:
            os.replace(temp, destination)
    finally:
        for temp, _ in pending:
            temp.unlink(missing_ok=True)
    print(f'Published [{arch}] runtime and WASM from {directory}; restart the page/worker together.')


def build_arch(arch, output_dir, args, toolchain, sources):
    profile = ARCH_PROFILES[arch]
    directory = (output_dir if output_dir is not None else (Path(NATIVE_DIR) / '.build' / profile['stage_subdir'])).resolve()
    if args.publish_only:
        publish(directory, arch)
        return
    extra_cxx = [profile['define']]
    cxxflags = CXXFLAGS + extra_cxx
    ldflags = LDFLAGS + profile['ldflags']
    metadata = build_metadata(toolchain, sources, arch=arch, cxxflags=cxxflags, ldflags=ldflags)
    directory.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        objects = list(executor.map(
            lambda source: compile_source(source, directory, toolchain, metadata['toolchain']['compiler_version'], extra_cxx),
            SRCS
        ))
    stem = profile['stem']
    output = directory / f'{stem}.js'
    command = [toolchain.emxx, *cxxflags, *ldflags, '-o', str(output), *map(str, objects), *LDLIBS]
    subprocess.run(command, cwd=NATIVE_DIR, env=toolchain.env, check=True)
    artifact_names = [f'{stem}.js', f'{stem}.wasm']
    if profile['publish_legacy_alias']:
        # Also link legacy stockcut.{js,wasm} name in staged/ so Emscripten's embedded .wasm filename matches stockcut.wasm
        legacy_out = directory / 'stockcut.js'
        legacy_cmd = [toolchain.emxx, *cxxflags, *ldflags, '-o', str(legacy_out), *map(str, objects), *LDLIBS]
        subprocess.run(legacy_cmd, cwd=NATIVE_DIR, env=toolchain.env, check=True)
        artifact_names.extend(['stockcut.js', 'stockcut.wasm'])
    if source_manifest()['sha256'] != sources['sha256']:
        raise RuntimeError('Sources changed during compilation; rebuild from a stable source tree before publishing.')
    metadata['link_command'] = command
    metadata['artifacts'] = {name: file_hash(directory / name) for name in artifact_names}
    (directory / 'build.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'Build [{arch}] staged at {directory}; application artifacts unchanged.')
    if args.publish:
        publish(directory, arch)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_toolchain_arguments(parser)
    parser.add_argument('--arch', choices=('desktop', 'mobile', 'all'), default='desktop',
                        help='Target WASM architecture profile (default: desktop)')
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--publish', action='store_true', help='Explicitly copy successful staged artifacts to js/')
    parser.add_argument('--publish-only', action='store_true', help='Publish an existing verified stage without compiling')
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    arches = ('desktop', 'mobile') if args.arch == 'all' else (args.arch,)
    if args.output_dir is not None and len(arches) > 1:
        parser.error('--output-dir cannot be used with --arch all')
    toolchain = None if args.publish_only else resolve_toolchain(args.emsdk, args.emxx, args.node)
    sources = None if args.publish_only else source_manifest()
    for arch in arches:
        build_arch(arch, args.output_dir, args, toolchain, sources)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
