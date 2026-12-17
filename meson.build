project(
  'hompack',
  ['fortran'],
  version : '0.2.0',
  meson_version: '>=1.5.0',
  default_options: [
    'buildtype=release',
    'b_ndebug=if-release',
    'hompack:blas_option=refblas',
    'hompack:build_shared=true',
    'hompack:build_examples=false',
    'hompack:build_tests=false',
  ],
)

# python
python = import('python').find_installation(pure: false)

# hompack (from subprojects)
hompack_lib = subproject('hompack').get_variable('hompack_lib')

if host_machine.system() == 'windows'
  hompack_so_name = 'hompack.dll'
elif host_machine.system() == 'darwin'
  hompack_so_name = 'libhompack.dylib'
else
  hompack_so_name = 'libhompack.so'
endif

# shared library for ctypes, copied into the package dir (subproject installs to libdir)
custom_target(
  'hompack_shared_copy',
  command: [
    python,
    '-c',
    'import shutil, sys; shutil.copy2(sys.argv[1], sys.argv[2])',
    hompack_lib,
    '@OUTPUT@',
  ],
  output: hompack_so_name,
  install: true,
  install_dir: join_paths(python.get_install_dir(), 'hompack'),
)

# license of the BLAS and LAPACK routines compiled into the library; the subproject install
# is skipped (see pyproject.toml), so it has to be installed from here
custom_target(
  'hompack_blas_license',
  command: [
    python,
    '-c',
    'import shutil, sys; shutil.copy2(sys.argv[1], sys.argv[2])',
    meson.project_source_root() / 'subprojects' / 'hompack' / 'external' / 'LICENSE',
    '@OUTPUT@',
  ],
  output: 'LICENSE-BLAS-LAPACK',
  install: true,
  install_dir: python.get_install_dir() / 'hompack',
)

python.install_sources(
  [
    'src/hompack/__init__.py',
    'src/hompack/_callbacks.py',
    'src/hompack/_driver.py',
    'src/hompack/_native.py',
    'src/hompack/_normal_flow.py',
    'src/hompack/_ode.py',
    'src/hompack/_options.py',
    'src/hompack/_problem.py',
    'src/hompack/_quasi_newton.py',
    'src/hompack/_result.py',
    'src/hompack/_solve.py',
    'src/hompack/_sparse.py',
    'src/hompack/py.typed',
  ],
  subdir: 'hompack',
)
