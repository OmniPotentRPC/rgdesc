project(
    'rgdesc',
    'c',
    'cpp',
    version: '0.5.4',
    license: 'MIT',
    meson_version: '>=1.1.0',
    default_options: [
        'c_std=c11',
        'cpp_std=c++20',
        'warning_level=3',
        'buildtype=debugoptimized',
    ],
)

fs = import('fs')
_msproot = meson.project_source_root()
rgdesc_inc = include_directories('include')

cc = meson.get_compiler('c')
cpp = meson.get_compiler('cpp')
cargo_prog = find_program('cargo', required: true)
rustc_prog = find_program('rustc', required: true)
_py = find_program('python3', 'python', required: true)

_cargo_env = {
    'CC': ' '.join(cc.cmd_array()),
    'CXX': ' '.join(cpp.cmd_array()),
    'RGDESC_NATIVE_TOOLCHAIN': cc.get_id() + ':' + cc.version() + '/' + cpp.get_id() + ':' + cpp.version(),
}

_rust_host = ''
foreach line : run_command(rustc_prog, '-vV', check: true).stdout().split('\n')
    if line.startswith('host: ')
        _rust_host = line.substring(6).strip()
    endif
endforeach
if _rust_host == ''
    error('rustc did not report its host target')
endif
_rust_linker_key = 'CARGO_TARGET_' + _rust_host.to_upper().replace('-', '_') + '_LINKER'
_cargo_env += {_rust_linker_key: cc.cmd_array()[-1]}

_rust_sys_deps = [dependency('threads')]
_pc_priv_libs = ['-lpthread']
if host_machine.system() == 'linux'
    if cc.has_link_argument('-ldl')
        _rust_sys_deps += declare_dependency(link_args: ['-ldl'])
    else
        _rust_sys_deps += cc.find_library('dl', required: true)
    endif
    if cc.has_link_argument('-lm')
        _rust_sys_deps += declare_dependency(link_args: ['-lm'])
    else
        _rust_sys_deps += cc.find_library('m', required: true)
    endif
    _pc_priv_libs += ['-ldl', '-lm']
elif host_machine.system() == 'darwin'
    if cc.has_link_argument('-lm')
        _rust_sys_deps += declare_dependency(link_args: ['-lm'])
    endif
    _pc_priv_libs += ['-lm']
endif

if host_machine.system() == 'darwin'
    _cargo_shared = 'librgdesc.dylib'
    _cargo_static = 'librgdesc.a'
elif host_machine.system() == 'windows'
    _cargo_shared = 'rgdesc.dll'
    _cargo_static = cc.get_id() == 'msvc' ? 'rgdesc.lib' : 'librgdesc.a'
else
    _cargo_shared = 'librgdesc.so'
    _cargo_static = 'librgdesc.a'
endif

_profile = get_option('buildtype') == 'debug' ? 'debug' : 'release'

_rs_raw = run_command(
    _py,
    '-c',
    'import pathlib, sys; r = pathlib.Path(sys.argv[1]); print("\\n".join(sorted(str(p.relative_to(r)) for p in r.glob("crates/*/src/**/*.rs"))))',
    _msproot,
    check: true,
).stdout().strip()
_rs_files = _rs_raw != '' ? _rs_raw.split('\n') : []

_inc_raw = run_command(
    _py,
    '-c',
    'import pathlib, sys; r = pathlib.Path(sys.argv[1]); print("\\n".join(sorted(str(p.relative_to(r)) for p in list(r.glob("include/**/*.h")) + list(r.glob("include/**/*.hpp")))))',
    _msproot,
    check: true,
).stdout().strip()
_inc_files = _inc_raw != '' ? _inc_raw.split('\n') : []

_dep_files = files(
    'crates/rgdesc-align/Cargo.toml',
    'crates/rgdesc-core/Cargo.toml',
    'crates/rgdesc-conf/Cargo.toml',
    'crates/rgdesc-capi/Cargo.toml',
) + files(_rs_files) + files(_inc_files)
if fs.is_file(_msproot / 'Cargo.lock')
    _dep_files += files('Cargo.lock')
endif

rgdesc_cargo = custom_target(
    'rgdesc-cargo',
    input: files('Cargo.toml', 'crates/rgdesc-capi/src/lib.rs'),
    depend_files: _dep_files,
    output: [_cargo_shared, _cargo_static],
    command: [
        _py,
        files('scripts/meson_cargo_build.py'),
        '--cargo', cargo_prog.full_path(),
        '--src-root', _msproot,
        '--package', 'rgdesc-capi',
        '--target-dir', meson.current_build_dir() / 'cargo-target',
        '--toolchain-hash-vars', 'CC,CXX,AR,CFLAGS,CXXFLAGS,CPPFLAGS,RGDESC_NATIVE_TOOLCHAIN',
        '--profile', _profile,
        '--locked', 'tracked-or-sdist',
        '--locked-env', 'RGDESC_CARGO_LOCKED',
        '--shared-name', _cargo_shared,
        '--static-name', _cargo_static,
        '--out-shared', '@OUTPUT0@',
        '--out-static', '@OUTPUT1@',
    ],
    env: _cargo_env,
    console: true,
    install: not meson.is_subproject(),
    install_dir: [get_option('libdir'), get_option('libdir')],
)

rgdesc_dep = declare_dependency(
    include_directories: rgdesc_inc,
    link_with: rgdesc_cargo[1],
    dependencies: _rust_sys_deps,
    version: meson.project_version(),
)
meson.override_dependency('rgdesc', rgdesc_dep)

if not meson.is_subproject()
    install_headers(
        'include/rgdesc.h',
        'include/rgdesc_version.h',
        'include/rgdesc.hpp',
    )
    install_headers(
        'include/dlpack/dlpack.h',
        subdir: 'dlpack',
    )

    pkg = import('pkgconfig')
    pkg.generate(
        name: 'rgdesc',
        description: 'Differentiable atomistic structural descriptors, exact 1st/2nd-order derivatives, and Riemannian pullback geometry',
        version: meson.project_version(),
        url: 'https://rgdesc.rgoswami.me',
        libraries: ['-lrgdesc'],
        libraries_private: _pc_priv_libs,
    )

    c_abi_test = executable(
        'c_abi_test',
        files('tests/c_abi_test.c'),
        dependencies: [rgdesc_dep],
    )
    test('c_abi_test', c_abi_test)

    cpp_api_test = executable(
        'cpp_api_test',
        files('tests/cpp_api_test.cpp'),
        dependencies: [rgdesc_dep],
    )
    test('cpp_api_test', cpp_api_test)

    eigen_dep = dependency('eigen3', required: false, include_type: 'system')
    if eigen_dep.found()
        eigen_test = executable(
            'eigen_test',
            files('tests/eigen_test.cpp'),
            dependencies: [rgdesc_dep, eigen_dep],
        )
        test('eigen_test', eigen_test)
    endif
endif
