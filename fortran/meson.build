project('rgdesc-fortran', 'fortran',
  version: '0.3.0',
  license: 'MIT',
  default_options: ['warning_level=2', 'buildtype=release']
)

rgdesc_c_dep = dependency('rgdesc', required: true)

rgdesc_fortran_lib = library('rgdesc_fortran',
  ['src/rgdesc_ffi.f90', 'src/rgdesc.f90'],
  dependencies: [rgdesc_c_dep],
  install: true,
)

rgdesc_fortran_dep = declare_dependency(
  link_with: rgdesc_fortran_lib,
  dependencies: [rgdesc_c_dep],
)

test_rgdesc_exe = executable('test_rgdesc_fortran',
  'test/test_rgdesc.f90',
  dependencies: [rgdesc_fortran_dep],
)
test('rgdesc_fortran_parity', test_rgdesc_exe)
